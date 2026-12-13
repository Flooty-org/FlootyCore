"""
    httpapi.jl

HTTP surface of the headless node. Flooty and other clients use this instead
of starting providers or reaching FlootyHub/FlootyCompute directly.
"""

"Raw TCP socket behind an HTTP stream (nothing when unavailable)."
function _raw_socket(http)
    try
        raw = HTTP.Connections.getrawstream(http.stream)
        return HTTP.IOExtras.tcpsocket(raw)
    catch
        return nothing
    end
end

"""
    _client_gone(http) -> Bool

Non-blocking check for a closed client socket. `isopen(http)` stays true after
the peer sends FIN, so peek at the raw socket: recv()==0 means EOF.
"""
function _client_gone(http)
    try
        raw = HTTP.Connections.getrawstream(http.stream)
        sock = HTTP.IOExtras.tcpsocket(raw)
        sock === nothing && return false
        # struct pollfd { int fd; short events; short revents; }
        pfd = Vector{UInt8}(undef, 8)
        GC.@preserve pfd unsafe_store!(Ptr{RawFD}(pointer(pfd)), Base.fd(sock), 1)
        unsafe_store!(Ptr{Int16}(pointer(pfd) + 4), Int16(0x1), 1)  # POLLIN
        unsafe_store!(Ptr{Int16}(pointer(pfd) + 6), Int16(0), 1)
        n = GC.@preserve pfd ccall(:poll, Cint, (Ptr{Cvoid}, Culong, Cint), pfd, 1, 0)
        n <= 0 && return false
        revents = unsafe_load(Ptr{Int16}(pointer(pfd) + 6))
        (revents & 0x10) != 0 && return true   # POLLHUP
        (revents & 0x08) != 0 && return true   # POLLERR
        if (revents & 0x01) != 0                # POLLIN: readable -> EOF?
            buf = Vector{UInt8}(undef, 1)
            m = ccall(:recv, Cint, (Cint, Ptr{Cvoid}, Csize_t, Cint),
                      Base.fd(sock), buf, 1, 0x02 | 0x40)
            m == 0 && return true
            if m < 0
                err = Base.Libc.errno()
                return !(err in (11, 4))
            end
        end
        return false
    catch
        return false
    end
end

"Socket peer state: :err (reset), :hup (FIN readable), or :none."
function _socket_status(http)
    try
        sock = _raw_socket(http)
        sock === nothing && return :none
        pfd = Vector{UInt8}(undef, 8)
        GC.@preserve pfd unsafe_store!(Ptr{RawFD}(pointer(pfd)), Base.fd(sock), 1)
        unsafe_store!(Ptr{Int16}(pointer(pfd) + 4), Int16(0x1), 1)
        unsafe_store!(Ptr{Int16}(pointer(pfd) + 6), Int16(0), 1)
        n = GC.@preserve pfd ccall(:poll, Cint, (Ptr{Cvoid}, Culong, Cint), pfd, 1, 0)
        n <= 0 && return :none
        revents = unsafe_load(Ptr{Int16}(pointer(pfd) + 6))
        (revents & 0x08) != 0 && return :err
        (revents & 0x10) != 0 && return :hup
        if (revents & 0x01) != 0
            buf = Vector{UInt8}(undef, 1)
            m = ccall(:recv, Cint, (Cint, Ptr{Cvoid}, Csize_t, Cint),
                      Base.fd(sock), buf, 1, 0x02 | 0x40)
            m == 0 && return :hup
            if m < 0 && !(Base.Libc.errno() in (11, 4))
                return :err
            end
        end
        return :none
    catch
        return :none
    end
end

function _client_disconnected(err)
    err isa Base.IOError || err isa Base.SystemError || return false
    message = sprint(showerror, err)
    return occursin("stream is closed", message) ||
           occursin("broken pipe", message) ||
           occursin("connection reset", message) ||
           occursin("EPIPE", message) ||
           occursin("ECONNRESET", message)
end

function _send_json(http, status::Int, obj)
    body = JSON.json(obj)
    try
        HTTP.setstatus(http, status)
        HTTP.setheader(http, "Content-Type" => "application/json; charset=utf-8")
        HTTP.setheader(http, "Content-Length" => string(sizeof(body)))
        HTTP.setheader(http, "Access-Control-Allow-Origin" => "*")
        HTTP.startwrite(http)
        write(http, body)
    catch err
        _client_disconnected(err) || rethrow()
        @debug "[FlootyCore] client disconnected before response" status
    end
    return nothing
end

function _read_request_body(http)
    method = http.message.method
    body = if method in ("POST", "PUT", "PATCH")
        try
            String(read(http))
        catch
            ""
        end
    else
        ""
    end
    try
        HTTP.closeread(http)
    catch
    end
    return body
end

function _json_dict(value)
    value === nothing && return Dict{String,Any}()
    value isa AbstractDict && return Dict{String,Any}(String(k) => v for (k, v) in pairs(value))
    return Dict{String,Any}()
end

function _ordered(value)
    value === nothing && return nothing
    value isa AbstractString && return String(value)
    value isa AbstractDict || return nothing
    out = FlootyStreams.OrderedDict{String,Any}()
    for (k, v) in pairs(value)
        out[String(k)] = v
    end
    return out
end

function _tool_parameters(schema)
    schema isa AbstractDict || return FlootyBase.ToolParameter[]
    props = get(schema, "properties", get(schema, "properties", nothing))
    props === nothing && return FlootyBase.ToolParameter[]
    required = Set(String.(get(schema, "required", get(schema, "required", String[]))))
    params = FlootyBase.ToolParameter[]
    for (name, info) in pairs(props)
        info_dict = info isa AbstractDict ? info : Dict{String,Any}()
        param_type = String(get(info_dict, "type", get(info_dict, "type", "string")))
        desc = String(get(info_dict, "description", get(info_dict, "description", "")))
        push!(params, FlootyBase.ToolParameter(String(name), param_type, desc;
                                               required=String(name) in required))
    end
    return params
end

function _parse_tool(raw)
    fn = get(raw, "function", get(raw, "function", raw))
    name = String(get(fn, "name", get(fn, "name", "")))
    desc = String(get(fn, "description", get(fn, "description", "")))
    schema = get(fn, "parameters", get(fn, "parameters", nothing))
    return FlootyStreams.OllamaTool("function",
        FlootyStreams.OllamaFunction(name, desc, _tool_parameters(schema)))
end

function _parse_tools(raw)
    raw === nothing && return nothing
    tools = FlootyStreams.OllamaTool[_parse_tool(t) for t in raw]
    return isempty(tools) ? nothing : tools
end

function _parse_tool_call(raw)
    fn = get(raw, "function", get(raw, "function", raw))
    name = String(get(fn, "name", get(fn, "name", "")))
    args = get(fn, "arguments", get(fn, "arguments", Dict{String,Any}()))
    if args isa AbstractString
        args = try
            JSON.parse(args; dicttype = Dict{String,Any})
        catch
            Dict{String,Any}()
        end
    end
    args_dict = try
        Dict{String,Any}(String(k) => v for (k, v) in pairs(args))
    catch
        Dict{String,Any}()
    end
    id = get(raw, "id", get(raw, "id", nothing))
    data = Dict{String,Any}(
        "function" => Dict{String,Any}(
            "name" => name,
            "arguments" => args_dict,
        ),
    )
    id === nothing || (data["id"] = String(id))
    return FlootyStreams.OllamaToolCall(data)
end

function _content_text(content)
    content === nothing && return ""
    content isa AbstractString && return String(content)
    if content isa AbstractVector
        io = IOBuffer()
        for part in content
            if part isa AbstractString
                print(io, part)
            else
                text = get(part, "text", nothing)
                text isa AbstractString && print(io, text)
            end
        end
        return String(take!(io))
    end
    return string(content)
end

_string_or(value, default::AbstractString) =
    value === nothing ? String(default) :
    value isa AbstractString ? String(value) : string(value)

_optional_string(value) =
    value === nothing ? nothing :
    value isa AbstractString ? String(value) : string(value)

function _parse_message(raw)
    tool_calls = get(raw, "tool_calls", get(raw, "tool_calls", nothing))
    calls = tool_calls === nothing ? nothing :
            FlootyStreams.OllamaToolCall[_parse_tool_call(t) for t in tool_calls]
    thinking = get(raw, "reasoning_content", get(raw, "thinking", nothing))
    content = get(raw, "content", get(raw, "content", ""))
    role = get(raw, "role", get(raw, "role", "user"))
    return FlootyStreams.OllamaMessage(
        role = _string_or(role, "user"),
        content = _content_text(content),
        thinking = _optional_string(thinking),
        tool_calls = (calls === nothing || isempty(calls)) ? nothing : calls,
        tool_name = _optional_string(get(raw, "tool_name", nothing)),
        tool_call_id = _optional_string(get(raw, "tool_call_id", nothing)),
    )
end

function _parse_messages(raw)
    raw === nothing && return FlootyStreams.OllamaMessage[]
    return FlootyStreams.OllamaMessage[_parse_message(m) for m in raw]
end

function _openai_tool_call(call)
    name = try
        FlootyAbstract.call_name(call)
    catch
        "unknown"
    end
    args = try
        FlootyAbstract.call_arguments(call)
    catch
        Dict{String,Any}()
    end
    id = try
        FlootyAbstract.call_id(call)
    catch
        nothing
    end
    data = Dict{String,Any}(
        "type" => "function",
        "function" => Dict{String,Any}(
            "name" => String(name),
            "arguments" => args isa AbstractString ? String(args) : JSON.json(args),
        ),
    )
    id === nothing || (data["id"] = String(id))
    return data
end

function _openai_response(resp::FlootyStreams.ChatResponse, model::AbstractString)
    msg = resp.message
    tool_calls = msg.tool_calls === nothing ? nothing :
                 [_openai_tool_call(c) for c in msg.tool_calls]
    message = Dict{String,Any}(
        "role" => msg.role,
        "content" => msg.content === nothing ? "" : msg.content,
    )
    tool_calls === nothing || (message["tool_calls"] = tool_calls)
    msg.thinking === nothing || (message["reasoning_content"] = msg.thinking)
    return (
        id = "chatcmpl-" * string(uuid4()),
        object = "chat.completion",
        created = round(Int, time()),
        model = String(model),
        choices = [(
            index = 0,
            message = message,
            finish_reason = tool_calls === nothing ?
                            something(resp.finish_reason, "stop") : "tool_calls",
        )],
        usage = (
            prompt_tokens = something(resp.prompt_eval_count, 0),
            completion_tokens = something(resp.eval_count, 0),
            total_tokens = something(resp.prompt_eval_count, 0) + something(resp.eval_count, 0),
        ),
    )
end

function _write_openai_chunk(http, resp, model::AbstractString, id::AbstractString,
                             created::Int; wlock=nothing)
    msg = resp.message
    delta = Dict{String,Any}("role" => msg.role)
    msg.content === nothing || (delta["content"] = msg.content)
    msg.thinking === nothing || (delta["reasoning_content"] = msg.thinking)
    has_tools = msg.tool_calls !== nothing && !isempty(msg.tool_calls)
    if has_tools
        calls = Dict{String,Any}[]
        for (i, c) in enumerate(msg.tool_calls)
            item = _openai_tool_call(c)
            item["index"] = i - 1
            push!(calls, item)
        end
        delta["tool_calls"] = calls
    end
    # OpenAI-stream clients (e.g. pi) require a terminal chunk carrying a
    # finish_reason before [DONE]; a bare [DONE] is technically valid SSE but
    # stricter clients reject it. The compute stream emits a final ChatResponse
    # with done=true — surface that as the terminal chunk. A non-done chunk
    # with tool calls also needs no finish_reason here (the terminal one does).
    finish_reason = resp.done ?
                    (has_tools ? "tool_calls" : something(resp.finish_reason, "stop")) : nothing
    payload = Dict{String,Any}(
        "id" => id,
        "object" => "chat.completion.chunk",
        "created" => created,
        "model" => String(model),
        "choices" => [Dict{String,Any}(
            "index" => 0, "delta" => delta, "finish_reason" => finish_reason)],
    )
    if finish_reason !== nothing &&
       (resp.prompt_eval_count !== nothing || resp.eval_count !== nothing)
        payload["usage"] = Dict{String,Any}(
            "prompt_tokens" => something(resp.prompt_eval_count, 0),
            "completion_tokens" => something(resp.eval_count, 0),
            "total_tokens" => something(resp.prompt_eval_count, 0) +
                              something(resp.eval_count, 0),
        )
    end
    if wlock === nothing
        write(http, "data: " * JSON.json(payload) * "\n\n")
        flush(http.stream)   # errors propagate: dead peer = disconnect signal
    else
        lock(wlock) do
            write(http, "data: " * JSON.json(payload) * "\n\n")
            flush(http.stream)
        end
    end
    return finish_reason !== nothing
end

function _write_openai_finish(http, model::AbstractString, id::AbstractString,
                              created::Int, reason::AbstractString = "stop")
    payload = (
        id = id,
        object = "chat.completion.chunk",
        created = created,
        model = String(model),
        choices = [(index = 0, delta = Dict{String,Any}(), finish_reason = String(reason))],
    )
    write(http, "data: " * JSON.json(payload) * "\n\n")
    try
        flush(http.stream)
    catch
    end
    return nothing
end

"True when `err` is (or wraps) a Julia cancellation request."
function _is_cancellation(err)
    err isa Base.CancellationRequest && return true
    err isa TaskFailedException || return false
    return occursin("CancellationRequest", sprint(showerror, err))
end

function _stream_openai(http, chunks, model::AbstractString;
                        first=nothing, state=nothing, cancel_src=nothing)
    HTTP.setstatus(http, 200)
    HTTP.setheader(http, "Content-Type" => "text/event-stream")
    HTTP.setheader(http, "Cache-Control" => "no-cache")
    HTTP.setheader(http, "Connection" => "keep-alive")
    HTTP.setheader(http, "Access-Control-Allow-Origin" => "*")
    HTTP.startwrite(http)
    # Bound writes to a dead/slow peer so a stuck flush cannot hang forever.
    try
        raw_sock = _raw_socket(http)
        if raw_sock !== nothing
            tv = zeros(UInt8, 16)
            GC.@preserve tv unsafe_store!(Ptr{Int64}(pointer(tv)), Int64(30), 1)
            GC.@preserve tv ccall(:setsockopt, Cint,
                                  (Cint, Cint, Cint, Ptr{Cvoid}, Cuint),
                                  Base.fd(raw_sock), 1, 21, tv, 16)
        end
    catch
    end
    id = "chatcmpl-" * string(uuid4())
    created = round(Int, time())
    saw_finish = false
    write_lock = ReentrantLock()
    # Event-driven watcher: block until the socket is readable, then
    # distinguish reset (cancel now) from FIN/half-close (probe with an SSE
    # comment under the write lock; only a failed probe proves full close).
    finished = Ref(false)
    # Event-driven watcher on a dedicated thread: block in poll() on
    # [client-socket, self-pipe]. Wakes instantly on peer close/reset and
    # on stream completion (self-pipe). No polling loop, no read stealing
    # (poll only reports readiness; HTTP.jl keeps sole ownership of reads).
    wake_fds = Int32[-1, -1]
    ccall(:pipe, Cint, (Ptr{Int32},), wake_fds) == 0 || error("pipe() failed")
    wake_r_fd, wake_w_fd = wake_fds[1], wake_fds[2]
    watcher = Threads.@spawn begin
        sock = _raw_socket(http)
        cancel_it = false
        if sock !== nothing
            pfd = Vector{UInt8}(undef, 16)
            GC.@preserve pfd unsafe_store!(Ptr{RawFD}(pointer(pfd)), Base.fd(sock), 1)
            unsafe_store!(Ptr{Int16}(pointer(pfd) + 4), Int16(0x1), 1)
            GC.@preserve pfd unsafe_store!(Ptr{Int32}(pointer(pfd) + 8), wake_r_fd, 1)
            unsafe_store!(Ptr{Int16}(pointer(pfd) + 12), Int16(0x1), 1)
            while !finished[] && isopen(http)
                n = GC.@preserve pfd ccall(:poll, Cint, (Ptr{Cvoid}, Culong, Cint), pfd, 2, -1)
                n < 0 && (Base.Libc.errno() == 4 && continue; break)
                wake_rev = unsafe_load(Ptr{Int16}(pointer(pfd) + 14))
                wake_rev != 0 && break
                status = _socket_status(http)
                if status == :err
                    cancel_it = true
                    break
                elseif status == :hup
                    probe_ok = false
                    if timedwait(() -> trylock(write_lock), 1.0) == :ok
                        try
                            write(http, ": ping\n\n")
                            flush(http.stream)
                            probe_ok = true
                        catch
                            probe_ok = false
                        end
                        unlock(write_lock)
                    end
                    cancel_it = !probe_ok
                    break
                end
            end
        end
        if cancel_it && !finished[] && cancel_src !== nothing
            Base.cancel!(cancel_src)
        end
        return nothing
    end
    try
        if first !== nothing
            saw_finish |= _write_openai_chunk(http, first, model, id, created; wlock = write_lock)
        end
        rest = Iterators.rest(chunks, state)
        try
            for resp in rest
                saw_finish |= _write_openai_chunk(http, resp, model, id, created; wlock = write_lock)
            end
        catch err
            # Client cancellation unwinds the bridge as CancellationRequest;
            # that is a normal disconnect, not a request failure.
            if _is_cancellation(err) || _client_disconnected(err)
                cancel_src === nothing || Base.cancel!(cancel_src)
            else
                rethrow()
            end
        end
        if isopen(http)
            # Some upstream streams never set done=true; emit a terminal chunk so
            # strict OpenAI clients do not fail with "Stream ended without finish_reason".
            saw_finish || _write_openai_finish(http, model, id, created, "stop")
            write(http, "data: [DONE]\n\n")
        end
    finally
        # Cancel only when the peer is actually gone (write failure / socket
        # closed), so the blocked HTTP readline in FlootyStreams unwinds and
        # closes the Hub stream. On normal completion the token stays alive,
        # otherwise HTTP pooled-connection monitor tasks inheriting it die
        # with unhandled CancellationRequest errors.
        if cancel_src !== nothing
            Base.cancel!(cancel_src)
        end
        finished[] = true
        ccall(:close, Cint, (Cint,), wake_w_fd)
        ccall(:close, Cint, (Cint,), wake_r_fd)
        # Bounded: never let a stuck watcher thread hold the handler open.
        timedwait(() -> istaskdone(watcher), 2.0)
        if chunks isa Channel
            try
                close(chunks)
            catch
            end
        end
    end
    return nothing
end

function _stream_ollama(http, chunks; first=nothing, state=nothing)
    HTTP.setstatus(http, 200)
    HTTP.setheader(http, "Content-Type" => "application/x-ndjson")
    HTTP.setheader(http, "Cache-Control" => "no-cache")
    HTTP.setheader(http, "Access-Control-Allow-Origin" => "*")
    HTTP.startwrite(http)
    first === nothing || _write_ollama_chunk(http, first)
    rest = Iterators.rest(chunks, state)
    try
        for resp in rest
            Base.@cancel_check
            _write_ollama_chunk(http, resp)
        end
    catch err
        (_is_cancellation(err) || _client_disconnected(err)) || rethrow()
    finally
        if chunks isa Channel
            try
                close(chunks)
            catch
            end
        end
    end
    return nothing
end

function _write_ollama_chunk(http, resp)
    write(http, JSON.json(resp) * "\n")
    flush(http.stream)
    return nothing
end

function _router(service::NodeService)
    service.router === nothing && error("node router is not running")
    return service.router
end

function _error_message(content)
    text = content === nothing ? "" : String(content)
    startswith(text, "Error: ") || return nothing
    message = strip(text[8:end])
    return isempty(message) ? "provider error" : message
end

function _send_chat_error(http, resp)
    message = _error_message(resp.message.content)
    message === nothing && return false
    _send_json(http, 502, (error = message,))
    return true
end

"""
    _client_id(http, data) -> Union{String,Nothing}

Identify the caller so the model host can give it a stable slot. Clients may
send `X-Flooty-Client-Id`; OpenAI's standard `user` field is the fallback.
"""
function _client_id(http, data)
    header = try
        HTTP.header(http.message, "X-Flooty-Client-Id", "")
    catch
        ""
    end
    id = isempty(header) ? get(data, "user", "") : header
    id === nothing && return nothing
    id isa AbstractString || (id = string(id))
    return isempty(id) ? nothing : String(id)
end

function _with_client(options, data, http)
    id = _client_id(http, data)
    opts = copy(options)
    id === nothing || (opts["flooty_client_id"] = id)
    return opts
end

function _handle_ollama_chat(service::NodeService, http, body::AbstractString)
    data = JSON.parse(body; dicttype = Dict{String,Any})
    model = String(get(data, "model", ""))
    messages = _parse_messages(get(data, "messages", nothing))
    stream = Bool(get(data, "stream", false))
    format = _ordered(get(data, "format", nothing))
    options = _with_client(_json_dict(get(data, "options", nothing)), data, http)
    tools = _parse_tools(get(data, "tools", nothing))
    resp = FlootyStreams.chat(_router(service), messages, model, stream,
                              format, isempty(options) ? nothing : options, tools)
    if stream && resp isa Channel
        next = iterate(resp)
        next === nothing && return _send_json(http, 502, (error = "empty response stream",))
        first, state = next
        _send_chat_error(http, first) && return nothing
        return _stream_ollama(http, resp; first=first, state=state)
    end
    _send_chat_error(http, resp) && return nothing
    return _send_json(http, 200, resp)
end

function _handle_ollama_generate(service::NodeService, http, body::AbstractString)
    data = JSON.parse(body; dicttype = Dict{String,Any})
    model = String(get(data, "model", ""))
    prompt = String(get(data, "prompt", ""))
    system = get(data, "system", nothing)
    messages = FlootyStreams.OllamaMessage[]
    system === nothing || push!(messages, FlootyStreams.OllamaMessage(role="system", content=String(system)))
    push!(messages, FlootyStreams.OllamaMessage(role="user", content=prompt))
    options = _with_client(_json_dict(get(data, "options", nothing)), data, http)
    resp = FlootyStreams.chat(_router(service), messages, model, false,
                              _ordered(get(data, "format", nothing)),
                              isempty(options) ? nothing : options, nothing)
    _send_chat_error(http, resp) && return nothing
    return _send_json(http, 200, (
        model = model,
        response = something(resp.message.content, ""),
        done = true,
        done_reason = "stop",
        prompt_eval_count = resp.prompt_eval_count,
        eval_count = resp.eval_count,
    ))
end

function _handle_openai_chat(service::NodeService, http, body::AbstractString)
    data = JSON.parse(body; dicttype = Dict{String,Any})
    model = String(get(data, "model", ""))
    messages = _parse_messages(get(data, "messages", nothing))
    stream = Bool(get(data, "stream", false))
    options = Dict{String,Any}()
    temp = get(data, "temperature", nothing)
    temp === nothing || (options["temperature"] = temp)
    effort = get(data, "reasoning_effort", nothing)
    effort === nothing || (options["reasoning_effort"] = effort)
    max_tokens = get(data, "max_completion_tokens",
                     get(data, "max_tokens", nothing))
    if max_tokens isa Number && max_tokens <= 1
        return _send_json(http, 400, (error = (
            message = "max_completion_tokens=$(max_tokens) leaves no room for a " *
                      "response; the conversation context is nearly full. " *
                      "Start a new session or compact the conversation.",
            type = "invalid_request_error",
            code = "context_length_exceeded",
        ),))
    end
    max_tokens === nothing || (options["num_predict"] = max_tokens)
    options = _with_client(options, data, http)
    tools = _parse_tools(get(data, "tools", nothing))
    cancel_src = Base.CancellationTokenSource()
    resp = Base.ScopedValues.with(Base.CANCEL_TOKEN => Base.CancellationToken(cancel_src)) do
        FlootyStreams.chat(_router(service), messages, model, stream,
                           nothing, isempty(options) ? nothing : options, tools)
    end
    if stream && resp isa Channel
        next = iterate(resp)
        next === nothing && return _send_json(http, 502, (error = "empty response stream",))
        first, state = next
        _send_chat_error(http, first) && return nothing
        return _stream_openai(http, resp, model; first=first, state=state,
                              cancel_src)
    end
    _send_chat_error(http, resp) && return nothing
    return _send_json(http, 200, _openai_response(resp, model))
end

function _model_tags(service::NodeService)
    models = [
        (
            name = m.name,
            model = m.name,
            modified_at = "",
            size = 0,
            digest = "",
            details = (
                parent_model = "",
                format = "gguf",
                family = "",
                families = String[],
                parameter_size = "",
                quantization_level = "",
            ),
        ) for m in node_models(service)
    ]
    return (models = models,)
end

function _openai_models(service::NodeService)
    data = [
        let entry = m.backend === :local ? FlootyHub.model_entry(m.model) : nothing
            (
                id = m.name,
                object = "model",
                created = 0,
                owned_by = m.backend === :local ? "flootyhub" : "flootycompute",
                meta = entry === nothing ? nothing :
                       (n_ctx = FlootyHub.model_context_window(entry),
                        max_tokens = FlootyHub.model_max_tokens(entry),
                        reasoning = lowercase(String(get(FlootyHub.model_defaults(entry),
                                                         "reasoning_effort", "off"))) != "off"),
            )
        end for m in node_models(service)
    ]
    return (object = "list", data = data)
end

"""
    node_http_handler(service) -> Function

Build the HTTP handler passed to `WebSocketServer(...; http_handler=...)`.
"""
function node_http_handler(service::NodeService)
    return http -> handle_node_http(service, http)
end

_hub_root(config::NodeConfig) = replace(_hub_openai_base(config), r"/v1$" => "")

"GET a JSON object, returning an error dict instead of throwing."
function _fetch_json(url::AbstractString)
    try
        r = HTTP.get(url; readtimeout = 15_000, retry = false)
        return JSON.parse(String(r.body); dicttype = Dict{String,Any})
    catch err
        return Dict{String,Any}("error" => sprint(showerror, err))
    end
end

# Forward a control call to this node's Hub (settings / cache stats) so clients
# read/set the model runtime through the node they already talk to, instead of
# the Hub's separate port.
function _hub_proxy_json(service, http, method::AbstractString, hub_path::AbstractString,
                         node_path::AbstractString, body = nothing)
    # Optional relay: when FLOOTY_CONTROL_URL points at ANOTHER node (e.g. an SSH
    # tunnel to the remote node that owns the model), forward to that node's
    # own control route so settings/cache reach the remote peer's Hub.
    override = strip(get(ENV, "FLOOTY_CONTROL_URL", ""))
    url = isempty(override) ? (_hub_root(service.config) * hub_path) :
                              (rstrip(override, '/') * node_path)
    resp = try
        method == "GET" ?
            HTTP.get(url; readtimeout = 15_000, retry = false) :
            HTTP.post(url, ["Content-Type" => "application/json"],
                      body === nothing ? "{}" : String(body);
                      readtimeout = 15_000, retry = false)
    catch e
        return _send_json(http, 502, (error = "hub unreachable: " * sprint(showerror, e),))
    end
    parsed = try
        JSON.parse(String(resp.body); dicttype = Dict{String,Any})
    catch
        (raw = String(resp.body),)
    end
    return _send_json(http, Int(resp.status), parsed)
end

function handle_node_http(service::NodeService, http)
    req = http.message
    method = req.method
    path = String(first(split(String(req.target), '?'; limit=2)))
    body = _read_request_body(http)

    if method == "OPTIONS"
        HTTP.setstatus(http, 204)
        HTTP.setheader(http, "Access-Control-Allow-Origin" => "*")
        HTTP.setheader(http, "Access-Control-Allow-Headers" => "Content-Type, Authorization, X-Flooty-Client-Id")
        HTTP.setheader(http, "Access-Control-Allow-Methods" => "GET, POST, OPTIONS")
        HTTP.startwrite(http)
        return nothing
    end

    try
        if method == "GET" && path == "/health"
            return _send_json(http, 200, (
                status = service.running ? "ok" : "stopped",
                running = service.running,
                node_id = service.compute === nothing ? "" : service.compute.nodeId,
                hub_url = _hub_openai_base(service.config),
            ))
        elseif method == "GET" && path == "/api/version"
            return _send_json(http, 200, (version = "0.2.0",))
        elseif method == "GET" && path == "/api/tags"
            return _send_json(http, 200, _model_tags(service))
        elseif method == "GET" && path == "/api/ps"
            return _send_json(http, 200, (models = [],))
        elseif method == "POST" && path == "/api/chat"
            return _handle_ollama_chat(service, http, body)
        elseif method == "POST" && path == "/api/generate"
            return _handle_ollama_generate(service, http, body)
        elseif method == "GET" && path == "/v1/models"
            return _send_json(http, 200, _openai_models(service))
        elseif method == "POST" && (path == "/v1/systemone" || path == "/api/systemone")
            data = try
                JSON.parse(body; dicttype = Dict{String,Any})
            catch
                return _send_json(http, 400, (error = "invalid JSON",))
            end
            model = String(get(data, "model", ""))
            questions = get(data, "questions", nothing)
            questions isa AbstractDict ||
                return _send_json(http, 400, (error = "questions (object) is required",))
            resp = try
                FlootyStreams.systemone_raw(_router(service), model, data)
            catch err
                return _send_json(http, 400, (error = sprint(showerror, err),))
            end
            return _send_json(http, 200, resp)
        elseif method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")
            return _handle_openai_chat(service, http, body)
        elseif method == "GET" && path == "/control/status"
            return _send_json(http, 200, node_status(service))
        elseif method == "GET" && path == "/control/ticket"
            return _send_json(http, 200, (ticket = node_ticket(service),))
        elseif method == "GET" && path == "/control/models"
            return _send_json(http, 200, (
                models = [_model_status(m) for m in node_models(service)],
            ))
        elseif method == "GET" && path == "/control/settings"
            return _hub_proxy_json(service, http, "GET", "/api/model/settings", "/control/settings")
        elseif method == "POST" && path == "/control/settings"
            return _hub_proxy_json(service, http, "POST", "/api/model/settings", "/control/settings", body)
        elseif method == "POST" && path == "/control/settings/reset"
            return _hub_proxy_json(service, http, "POST", "/api/model/settings/reset", "/control/settings/reset", "{}")
        elseif method == "POST" && path == "/control/unload"
            return _hub_proxy_json(service, http, "POST", "/api/model/unload", "/control/unload", body)
        elseif method == "GET" && path == "/control/cache"
            return _hub_proxy_json(service, http, "GET", "/api/model/cache/stats", "/control/cache")
        elseif method == "GET" && path == "/control/slots"
            # Unified report: a real llama-server's native /props+/slots when
            # present, else the FlootyHub /api/model/slots. Relay when a remote
            # control URL is configured (the remote node answers for its backend).
            override = strip(get(ENV, "FLOOTY_CONTROL_URL", ""))
            if !isempty(override)
                return _send_json(http, 200, _fetch_json(rstrip(override, '/') * "/control/slots"))
            end
            report = try
                FlootyStreams.llamacpp_slot_report(_hub_root(service.config))
            catch err
                Dict{String,Any}("backend" => "error", "available" => false,
                                 "error" => sprint(showerror, err))
            end
            return _send_json(http, 200, report)
        elseif method == "GET" && path == "/props"
            target = String(req.target)
            query = occursin('?', target) ? split(target, '?'; limit = 2)[2] : ""
            model = ""
            for part in split(query, '&'; keepempty = false)
                kv = split(part, '='; limit = 2)
                if length(kv) == 2 && kv[1] == "model"
                    model = String(kv[2])
                end
            end
            bare = replace(model, r"^hub:" => "")
            entry = isempty(bare) ? nothing : FlootyHub.model_entry(bare)
            n_ctx = entry === nothing ? 0 : FlootyHub.model_context_window(entry)
            return _send_json(http, 200, (
                default_generation_settings = (n_ctx = n_ctx,
                    max_tokens = entry === nothing ? 0 : FlootyHub.model_max_tokens(entry)),
                chat_template = "",
                build_info = "flootyhub",
            ))
        elseif method == "GET" && path == "/control/props"
            override = strip(get(ENV, "FLOOTY_CONTROL_URL", ""))
            base = isempty(override) ? _hub_root(service.config) : rstrip(override, '/')
            isempty(override) ||
                return _send_json(http, 200, _fetch_json(base * "/control/props"))
            props = try
                FlootyStreams.llamacpp_props(FlootyStreams.LlamaCppNative(baseURL = base))
            catch
                nothing
            end
            return _send_json(http, 200, (available = props !== nothing, props = props))
        elseif method == "POST" && path == "/control/slots/restore"
            return _hub_proxy_json(service, http, "POST", "/api/model/slots/restore",
                                   "/control/slots/restore", body)
        elseif method == "POST" && path == "/control/slots/delete"
            return _hub_proxy_json(service, http, "POST", "/api/model/slots/delete",
                                   "/control/slots/delete", body)
        elseif method == "POST" && (path == "/control/slots/clear" || path == "/control/cache/clear")
            return _hub_proxy_json(service, http, "POST", "/api/model/cache/clear",
                                   path, body)
        elseif method == "POST" && path == "/control/join"
            data = JSON.parse(body; dicttype = Dict{String,Any})
            ticket = String(get(data, "ticket", ""))
            isempty(ticket) && return _send_json(http, 400, (error = "ticket is required",))
            @async begin
                try
                    join_network!(service, ticket)
                catch err
                    @warn "[FlootyCore] async join failed" exception = err
                end
            end
            return _send_json(http, 200, (ok = true, joining = true, status = node_status(service)))
        elseif method == "POST" && path == "/control/share"
            data = JSON.parse(body; dicttype = Dict{String,Any})
            auth = String(get(data, "auth", service.config.zrok_auth))
            name = String(get(data, "name", service.config.zrok_name))
            url = start_share!(service; auth=auth, name=name)
            return _send_json(http, isempty(url) ? 502 : 200,
                              (url = url, token = service.share_token))
        elseif method == "POST" && path == "/control/unshare"
            stop_share!(service)
            return _send_json(http, 200, (ok = true,))
        else
            return _send_json(http, 404, (error = "unknown route: $method $path",))
        end
    catch e
        if _client_disconnected(e)
            @debug "[FlootyCore] client disconnected during request" method path
            return nothing
        end
        @error "[FlootyCore] HTTP request failed" method path exception=(e, catch_backtrace())
        return _send_json(http, 500, (error = sprint(showerror, e),))
    end
end
