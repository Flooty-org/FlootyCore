"""
    httpapi.jl

HTTP surface of the headless node. Flooty and other clients use this instead
of starting providers or reaching FlootyHub/FlootyCompute directly.
"""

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
    # OpenAI-compatible clients (including Pi) replay assistant reasoning in
    # `reasoning_content`; Qwen4's preserve_thinking mode requires it.
    thinking = get(raw, "reasoning_content", get(raw, "thinking", nothing))
    content = get(raw, "content", get(raw, "content", ""))
    if content isa AbstractVector
        text = IOBuffer()
        for part in content
            ptype = String(get(part, "type", ""))
            if ptype == "thinking"
                piece = String(get(part, "thinking", get(part, "text", "")))
                thinking = isempty(String(thinking === nothing ? "" : thinking)) ?
                           piece : string(thinking, piece)
            elseif ptype in ("toolCall", "tool_call")
                call = _parse_tool_call(part)
                calls = calls === nothing ? FlootyStreams.OllamaToolCall[] : calls
                push!(calls, call)
            elseif ptype in ("text", "input_text")
                print(text, get(part, "text", ""))
            end
        end
        content = String(take!(text))
    end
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
            finish_reason = tool_calls === nothing ? "stop" : "tool_calls",
        )],
        usage = (
            prompt_tokens = something(resp.prompt_eval_count, 0),
            completion_tokens = something(resp.eval_count, 0),
            total_tokens = something(resp.prompt_eval_count, 0) + something(resp.eval_count, 0),
        ),
    )
end

function _write_openai_chunk(http, resp, model::AbstractString, id::AbstractString,
                             created::Int)
    msg = resp.message
    delta = Dict{String,Any}("role" => msg.role)
    msg.content === nothing || (delta["content"] = msg.content)
    msg.thinking === nothing || (delta["reasoning_content"] = msg.thinking)
    if msg.tool_calls !== nothing && !isempty(msg.tool_calls)
        calls = Dict{String,Any}[]
        for (i, c) in enumerate(msg.tool_calls)
            item = _openai_tool_call(c)
            item["index"] = i - 1
            push!(calls, item)
        end
        delta["tool_calls"] = calls
    end
    # Ollama-shaped streams mark their terminal chunk with `done`; surface that
    # as an OpenAI `finish_reason` so clients do not report
    # "Stream ended without finish_reason".
    finished = hasproperty(resp, :done) && resp.done === true
    has_calls = msg.tool_calls !== nothing && !isempty(msg.tool_calls)
    finish_reason = finished ? (has_calls ? "tool_calls" : "stop") : nothing
    payload = (
        id = id,
        object = "chat.completion.chunk",
        created = created,
        model = String(model),
        choices = [(index = 0, delta = delta, finish_reason = finish_reason)],
    )
    write(http, "data: " * JSON.json(payload) * "\n\n")
    flush(http.stream)
    return finish_reason !== nothing
end

function _write_openai_finish(http, model::AbstractString, id::AbstractString, created::Int,
                              reason::AbstractString = "stop")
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

function _stream_openai(http, chunks, model::AbstractString; first=nothing, state=nothing)
    HTTP.setstatus(http, 200)
    HTTP.setheader(http, "Content-Type" => "text/event-stream")
    HTTP.setheader(http, "Cache-Control" => "no-cache")
    HTTP.setheader(http, "Connection" => "keep-alive")
    HTTP.setheader(http, "Access-Control-Allow-Origin" => "*")
    HTTP.startwrite(http)
    id = "chatcmpl-" * string(uuid4())
    created = round(Int, time())
    max_seconds = something(tryparse(Float64, get(ENV, "FLOOTY_MAX_GENERATION_SECONDS", "")),
                            300.0)
    deadline = time() + max(1.0, max_seconds)
    try
    saw_finish = false
    saw_tool_calls = false
    has_calls(resp) = hasproperty(resp, :message) &&
                      resp.message.tool_calls !== nothing &&
                      !isempty(resp.message.tool_calls)
    if first !== nothing
        saw_tool_calls |= has_calls(first)
        saw_finish |= _write_openai_chunk(http, first, model, id, created)
    end
    rest = Iterators.rest(chunks, state)
    for resp in rest
        if time() > deadline
            break
        end
        saw_tool_calls |= has_calls(resp)
        saw_finish |= _write_openai_chunk(http, resp, model, id, created)
    end
    # Some upstream streams close without a terminal chunk carrying
    # finish_reason. Emit one so OpenAI-compatible clients know the stream
    # completed normally.
    saw_finish || _write_openai_finish(http, model, id, created,
                                       saw_tool_calls ? "tool_calls" : "stop")
    write(http, "data: [DONE]\n\n")
    finally
        # Closing the upstream channel aborts the hub request when the client
        # disconnects, instead of letting the model generate for nobody.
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
    for resp in rest
        _write_ollama_chunk(http, resp)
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

function _handle_ollama_chat(service::NodeService, http, body::AbstractString)
    data = JSON.parse(body; dicttype = Dict{String,Any})
    model = String(get(data, "model", ""))
    messages = _parse_messages(get(data, "messages", nothing))
    stream = Bool(get(data, "stream", false))
    format = _ordered(get(data, "format", nothing))
    options = _json_dict(get(data, "options", nothing))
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
    options = _json_dict(get(data, "options", nothing))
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
    # OpenAI's newer field takes precedence; some clients still send max_tokens.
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
    tools = _parse_tools(get(data, "tools", nothing))
    resp = FlootyStreams.chat(_router(service), messages, model, stream,
                              nothing, isempty(options) ? nothing : options, tools)
    if stream && resp isa Channel
        next = iterate(resp)
        next === nothing && return _send_json(http, 502, (error = "empty response stream",))
        first, state = next
        _send_chat_error(http, first) && return nothing
        return _stream_openai(http, resp, model; first=first, state=state)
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
        (
            id = m.name,
            object = "model",
            created = 0,
            owned_by = m.backend === :local ? "flootyhub" : "flootycompute",
        ) for m in node_models(service)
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

function handle_node_http(service::NodeService, http)
    req = http.message
    method = req.method
    path = String(first(split(String(req.target), '?'; limit=2)))
    body = _read_request_body(http)

    if method == "OPTIONS"
        HTTP.setstatus(http, 204)
        HTTP.setheader(http, "Access-Control-Allow-Origin" => "*")
        HTTP.setheader(http, "Access-Control-Allow-Headers" => "Content-Type, Authorization")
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
