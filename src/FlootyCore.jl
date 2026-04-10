module FlootyCore

using Dates
using UUIDs
using JSON3
using Logging

# Disable Julia @info/@debug logging for cleaner console output
disable_logging(Logging.Info)

using FlootyAbstract
using FlootyAbstract: create_message, content, AbstractFlootyError, AbstractMessage, provider, list_provider_models, context, tools, create_agent, call_name, call_arguments, execute_tool, response_message, response_has_tool_calls

using FlootyAgents
using FlootySessions
using FlootySessions: Session, SessionManager, session_tools, list_default_tools, create_session!, set_active_session!, get_active_session, get_session, list_sessions, close_session!, get_messages, add_message!, get_full_history

using FlootyWebSockets
using FlootyWebSockets: WebSocketServer, start_server!, stop_server!, SessionInfo, ListModelsRequest, ListModelsResponse, ModelInfo, StreamChunkEvent, StreamCompleteEvent, SaveSessionsRequest, SaveSessionsResponse, SetModelRequest, SetModelResponse, DeleteMessageRequest, EditMessageRequest, GenerateNameRequest, ExecuteToolRequest, EditAndRegenerateRequest, MessageDeletedResponse, MessageEditedResponse, NameGeneratedResponse, ToolExecutedResponse, EditAndRegenerateResponse, ToolCallEvent, MessageItem, ListFilesRequest, ListFilesResponse, FileInfo

using FlootyBase
using FlootyStreams
using HTTP
using JSON3
using NamedPorts

# Bootstrap.jl removed — bootstrap logic is now in FlootyStreams/PeerCompute

export ServerConfig, run_server
export CoreProtocolHandler, CoreModel

struct ServerConfig
    host::String
    port::Int
    function ServerConfig(; host="0.0.0.0", port=8081)
        new(host, port)
    end
end

# ═══════════════════════════════════════════════════════════════════════
# Core Model - Holds server state like TuiModel
# ═══════════════════════════════════════════════════════════════════════
mutable struct CoreModel
    manager::SessionManager
    active_server::Union{WebSocketServer, Nothing}

    function CoreModel()
        new(SessionManager(), nothing)
    end
end

# Global model instance (like TUI's model)
const CORE_MODEL = Ref{Union{CoreModel, Nothing}}(nothing)

function get_model()::CoreModel
    if CORE_MODEL[] === nothing
        CORE_MODEL[] = CoreModel()
    end
    return CORE_MODEL[]
end

mutable struct CoreProtocolHandler <: FlootyAbstract.AbstractServerProtocol
    current_connection::Union{FlootyWebSockets.WebSocketConnection, Nothing}

    function CoreProtocolHandler()
        new(nothing)
    end
end

# Helper function to send message to all connected clients
function broadcast_message(model::CoreModel, msg::FlootyAbstract.AbstractProtocolMessage)
    if model.active_server !== nothing && !isempty(model.active_server.connections)
        for conn in values(model.active_server.connections)
            try
                FlootyAbstract.send_message(conn, msg)
            catch e
                @warn "Failed to send message to connection" error=e connection_id=conn.id
            end
        end
    end
end

function _dispatch_request(handler::CoreProtocolHandler, msg::FlootyAbstract.AbstractClientRequest)
    model = get_model()

    if msg isa IdentifyRequest
        return handle_identify(handler, msg)
    elseif msg isa CreateSessionRequest
        return handle_create_session(handler, msg, model)
    elseif msg isa ListSessionsRequest
        return handle_list_sessions(handler, msg, model)
    elseif msg isa SwitchSessionRequest
        return handle_switch_session(handler, msg, model)
    elseif msg isa CloseSessionRequest
        return handle_close_session(handler, msg, model)
    elseif msg isa SendMessageRequest
        return handle_send_message(handler, msg, model)
    elseif msg isa GetMessagesRequest
        return handle_get_messages(handler, msg, model)
    elseif msg isa InterruptRequest
        return handle_interrupt(handler, msg)
    elseif msg isa PingRequest
        return handle_ping(handler, msg)
    elseif msg isa ListModelsRequest
        return handle_list_models(handler, msg)
    elseif msg isa SaveSessionsRequest
        return handle_save_sessions(handler, msg, model)
    elseif msg isa SetModelRequest
        return handle_set_model(handler, msg, model)
    elseif msg isa DeleteMessageRequest
        return handle_delete_message(handler, msg, model)
    elseif msg isa EditMessageRequest
        return handle_edit_message(handler, msg, model)
    elseif msg isa GenerateNameRequest
        return handle_generate_name(handler, msg, model)
    elseif msg isa ExecuteToolRequest
        return handle_execute_tool(handler, msg, model)
    elseif msg isa EditAndRegenerateRequest
        return handle_edit_and_regenerate(handler, msg, model)
    elseif msg isa ListFilesRequest
        return handle_list_files(handler, msg)
    else
        return ErrorResponse("error", "unknown_type", "Unknown request type: $(typeof(msg))", now())
    end
end

function logged_handle_request(dispatch_fn, handler::CoreProtocolHandler, msg::FlootyAbstract.AbstractClientRequest)
    @info "Handling request" type=typeof(msg) connection_id=handler.current_connection !== nothing ? handler.current_connection.id : "none"
    try
        response = dispatch_fn(handler, msg)
        @info "Request handled" response_type=typeof(response)
        return response
    catch e
        @error "Request handling failed" error=e msg_type=typeof(msg)
        return ErrorResponse("error", "internal_error", "Internal error: $e", now())
    end
end

function FlootyAbstract.handle_client_request(handler::CoreProtocolHandler, msg::FlootyAbstract.AbstractClientRequest)
    logged_handle_request(_dispatch_request, handler, msg)
end

function handle_identify(handler::CoreProtocolHandler, req::IdentifyRequest)
    return WelcomeResponse("welcome", string(uuid4()), "0.1.0", now())
end

function handle_create_session(handler::CoreProtocolHandler, req::CreateSessionRequest, model::CoreModel)
    # Use default provider/model if not specified
    provider_str = isempty(req.provider) ? "ollama" : req.provider
    provider_sym = Symbol(provider_str)
    model_name = isempty(req.model) ? "kimi-k2.5:cloud" : req.model

    prov = FlootyAbstract.create_provider_instance(provider_sym)

    session_tools = list_default_tools()
    built_tools = try
        [FlootyAbstract.build_tool(t, prov) for t in session_tools]
    catch e
        @warn "Failed to build tools, continuing without tools" error=e
        []
    end

    agent = create_agent("Assistant", provider_sym; model=model_name, tools=built_tools)
    session = create_session!(model.manager, req.name; root_agent=agent)
    set_active_session!(model.manager, session.id)

    # Store the model name in session
    session.metadata["model"] = model_name
    session.metadata["provider"] = req.provider

    return SessionCreatedResponse(
        "session_created",
        string(session.id),
        session.name,
        req.provider,
        model_name,
        string(session.created_at),
        now()
    )
end

function handle_list_sessions(handler::CoreProtocolHandler, req::ListSessionsRequest, model::CoreModel)
    sessions = list_sessions(model.manager)
    active_id = model.manager.active_session_id

    session_infos = map(sessions) do s
        msg_count = s.root_agent !== nothing ? length(get_messages(s.root_agent.context)) : 0
        provider = get(s.metadata, "provider", "ollama")
        model_name = get(s.metadata, "model", "")
        SessionInfo(string(s.id), s.name, provider, model_name, string(s.created_at), msg_count)
    end
    return SessionsListResponse("sessions_list", session_infos,
        active_id === nothing ? "" : string(active_id), now())
end

function handle_switch_session(handler::CoreProtocolHandler, req::SwitchSessionRequest, model::CoreModel)
    try
        id = UUID(req.session_id)
        if set_active_session!(model.manager, id)
            return SessionSwitchedResponse("session_switched", req.session_id, now())
        else
            return ErrorResponse("error", "session_not_found", "Session not found: $(req.session_id)", now())
        end
    catch e
        return ErrorResponse("error", "invalid_id", "Invalid session ID: $(e)", now())
    end
end

function handle_close_session(handler::CoreProtocolHandler, req::CloseSessionRequest, model::CoreModel)
    try
        id = UUID(req.session_id)
        close_session!(model.manager, id)
        return SessionClosedResponse("session_closed", req.session_id, now())
    catch e
        return ErrorResponse("error", "close_failed", "Failed to close session: $(e)", now())
    end
end

function handle_send_message(handler::CoreProtocolHandler, req::SendMessageRequest, model::CoreModel)
    # Look up session by ID from request, not active session
    if req.session_id === nothing || isempty(req.session_id)
        return ErrorResponse("error", "no_session_id", "No session ID provided", now())
    end

    try
        session_id = UUID(req.session_id)
        session = lock(model.manager.lock) do
            get(model.manager.sessions, session_id, nothing)
        end

        if session === nothing
            return ErrorResponse("error", "session_not_found", "Session not found: $(req.session_id)", now())
        end

        agent = FlootySessions.get_active_agent(session)
        if agent === nothing
            return ErrorResponse("error", "no_agent", "Session has no agent", now())
        end

        @info "handle_send_message: Sending message to agent" content=req.content model=agent.model tools_count=length(agent.tools) attachments_count=isa(req.attachments, Vector) ? length(req.attachments) : 0

        # Add user message via FlootyAgents chat
        # Use auto_tools=false to allow client to control tool execution
        result = try
            # Check if we have attachments
            if isa(req.attachments, Vector) && !isempty(req.attachments)
                # Create attachments from request data
                prov = provider(agent)
                attachment_paths = String[]
                mime_types = String[]
                for att_info in req.attachments
                    if haskey(att_info, "path")
                        push!(attachment_paths, att_info["path"])
                        push!(mime_types, get(att_info, "mime", ""))
                    end
                end
                attachments = FlootyAbstract.create_attachments(prov, attachment_paths, mime_types)
                FlootyAbstract.chat(agent, req.content, attachments; stream=false, auto_tools=false)
            else
                FlootyAbstract.chat(agent, req.content; stream=false, auto_tools=false)
            end
        catch e
            # Add error as a tool message to agent's context (shows in red in TUI)
            error_msg = "Error: $(sprint(showerror, e))"
            @error "handle_send_message: chat failed" error=error_msg
            prov = provider(agent)
            error_tool_msg = create_message(prov, "tool", error_msg)
            FlootyAbstract.add_message!(agent.context, error_tool_msg)
            nothing
        end

        @info "handle_send_message: Got result from chat" result_type=typeof(result) has_result=(result !== nothing)

        if result !== nothing && response_has_tool_calls(result)
            msg = response_message(result)
            msg_tool_calls = tool_calls(msg)
            @info "handle_send_message: Message has tool_calls" tool_calls=(msg_tool_calls !== nothing && !isempty(msg_tool_calls)) tool_calls_count=(msg_tool_calls === nothing ? 0 : length(msg_tool_calls))

            messages = get_messages(agent.context)
            if isempty(messages) || role(last(messages)) != "assistant" || content(last(messages)) != content(msg)
                @info "handle_send_message: Adding assistant message with tool_calls to context"
                FlootyAbstract.add_message!(agent.context, msg)
            end
        end

        # Only trigger streaming if we got a valid result
        if result !== nothing && model.active_server !== nothing && !isempty(model.active_server.connections)
            @async _stream_response(model, session, agent, model)
        end

        return MessageAckResponse("message_ack", string(session.id), now())
    catch e
        return ErrorResponse("error", "invalid_session_id", "Invalid session ID: $(e)", now())
    end
end

function _stream_response(model::CoreModel, session::Session, agent, model_ref::CoreModel)
    try
        # Check last message for tool calls
        messages = get_messages(agent.context)
        @info "_stream_response called" message_count=length(messages)
        if isempty(messages)
            @info "_stream_response: no messages, returning"
            return
        end

        last_msg = last(messages)
        last_content = content(last_msg)
        content_len = last_content === nothing ? 0 : length(last_content)
        @info "_stream_response: last message" role=role(last_msg) content_len=content_len msg_type=typeof(last_msg)

        msg_tool_calls = tool_calls(last_msg)
        @info "_stream_response: tool_calls" has_tool_calls=(msg_tool_calls !== nothing) tool_calls_count=(msg_tool_calls === nothing ? 0 : length(msg_tool_calls))

        if msg_tool_calls !== nothing && !isempty(msg_tool_calls)
            @info "_stream_response: tool calls detected, queueing $(length(msg_tool_calls)) tool calls"

            # Queue all tool calls for sequential processing
            pending_tools = Dict{String,Any}[]
            for tc in msg_tool_calls
                tool_call_id = string(uuid4())
                tool_name = call_name(tc)
                args = call_arguments(tc)
                args_dict = args === nothing ? Dict{String,Any}() : args

                push!(pending_tools, Dict(
                    "tool_call_id" => tool_call_id,
                    "tool_name" => tool_name,
                    "arguments" => args_dict
                ))
            end

            session.metadata["pending_tool_calls"] = pending_tools
            session.metadata["current_tool_index"] = 1
            session.metadata["agent"] = agent
            session.metadata["streaming_session"] = session

            first_tool = pending_tools[1]
            _add_tool_request_message!(agent, first_tool["tool_name"], first_tool["arguments"])

            tool_event = ToolCallEvent(
                "tool_call",
                string(session.id),
                first_tool["tool_call_id"],
                first_tool["tool_name"],
                Dict{String,String}(k => string(v) for (k, v) in first_tool["arguments"]),
                now()
            )
            broadcast_message(model, tool_event)
            @info "_stream_response: First ToolCallEvent broadcast, waiting for approval"
            return
        end

        @info "_stream_response: no tool calls, streaming content"
        # No tool calls - stream the response content
        msg_content = content(last_msg)
        msg_content = msg_content === nothing ? "" : msg_content

        broadcast_message(model, StreamChunkEvent("stream_chunk", msg_content, string(session.id), now()))
        broadcast_message(model, StreamCompleteEvent("stream_complete", string(session.id), msg_content, now()))
        @info "_stream_response: stream events broadcasted"

    catch e
        @error "_stream_response error" error=e
        error_msg = "Error: $(sprint(showerror, e))"
        # Add error to agent's context if available (shows in red in TUI)
        if @isdefined(agent) && agent !== nothing
            try
                prov = provider(agent)
                error_msg_obj = create_message(prov, "tool", error_msg)
                FlootyAbstract.add_message!(agent.context, error_msg_obj)
            catch
                # Ignore errors when adding error message
            end
        end
        broadcast_message(model, StreamCompleteEvent("stream_complete", string(session.id), error_msg, now()))
    end
end

function handle_get_messages(handler::CoreProtocolHandler, req::GetMessagesRequest, model::CoreModel)
    # Look up session by ID from request, not active session
    if req.session_id === nothing || isempty(req.session_id)
        return ErrorResponse("error", "no_session_id", "No session ID provided", now())
    end

    try
        session_id = UUID(req.session_id)
        session = lock(model.manager.lock) do
            get(model.manager.sessions, session_id, nothing)
        end

        if session === nothing
            return ErrorResponse("error", "session_not_found", "Session not found: $(req.session_id)", now())
        end

        # Use agent from session metadata (set during streaming) to ensure consistency
        agent = get(session.metadata, "agent", nothing)
        if agent === nothing
            # Fallback to active agent if not in metadata
            agent = FlootySessions.get_active_agent(session)
        end
        if agent === nothing
            return MessagesListResponse("messages_list", req.session_id, MessageItem[], now())
        end

        messages = get_full_history(agent.context)
        @info "handle_get_messages: $(length(messages)) messages in context for session $(req.session_id)"
        msg_items = map(messages) do m
            msg_timestamp = unix2datetime(m.timestamp)
            msg = m.message
            msg_content = content(msg)
            content_len = msg_content === nothing ? 0 : length(msg_content)
            @info "  Message: role=$(role(msg)) content_len=$(content_len)"
            MessageItem(msg, msg_timestamp, agent.model, agent.name)
        end

        return MessagesListResponse("messages_list", req.session_id, msg_items, now())
    catch e
        return ErrorResponse("error", "invalid_session_id", "Invalid session ID: $(e)", now())
    end
end

function handle_interrupt(handler::CoreProtocolHandler, req::InterruptRequest)
    return InterruptedResponse("interrupted", now())
end

function handle_ping(handler::CoreProtocolHandler, req::PingRequest)
    return PongResponse("pong", now())
end

function handle_list_files(handler::CoreProtocolHandler, req::ListFilesRequest)
    try
        path = isempty(req.path) || req.path == "." ? pwd() : req.path
        
        if !isdir(path)
            return ListFilesResponse("files_list", req.path, FileInfo[], "Not a directory: $path", now())
        end
        
        files = FileInfo[]
        
        # Always add parent directory entry if not at root
        if path != "/" && !isempty(path)
            parent = dirname(realpath(path))
            push!(files, FileInfo("..", parent, true, 0, "", "inode/directory"))
        end
        
        for entry in readdir(path)
            full_path = joinpath(path, entry)
            try
                is_dir = isdir(full_path)
                size = is_dir ? 0 : filesize(full_path)
                modified = Dates.format(Dates.unix2datetime(mtime(full_path)), "yyyy-mm-dd HH:MM:SS")
                
                # Guess mime type
                mime = if is_dir
                    "inode/directory"
                else
                    if endswith(entry, ".txt") || endswith(entry, ".md")
                        "text/plain"
                    elseif endswith(entry, ".jl")
                        "text/julia"
                    elseif endswith(entry, ".py")
                        "text/x-python"
                    elseif endswith(entry, ".js")
                        "application/javascript"
                    elseif endswith(entry, ".json")
                        "application/json"
                    elseif endswith(entry, ".png")
                        "image/png"
                    elseif endswith(entry, ".jpg") || endswith(entry, ".jpeg")
                        "image/jpeg"
                    elseif endswith(entry, ".gif")
                        "image/gif"
                    elseif endswith(entry, ".webp")
                        "image/webp"
                    elseif endswith(entry, ".html") || endswith(entry, ".htm")
                        "text/html"
                    elseif endswith(entry, ".css")
                        "text/css"
                    else
                        "application/octet-stream"
                    end
                end
                
                push!(files, FileInfo(entry, full_path, is_dir, size, modified, mime))
            catch e
                @warn "Failed to stat file" entry=entry error=e
            end
        end
        
        # Sort: directories first, then by name
        sort!(files, by=f -> (f.is_dir ? 0 : 1, lowercase(f.name)))
        
        return ListFilesResponse("files_list", path, files, nothing, now())
    catch e
        return ListFilesResponse("files_list", req.path, FileInfo[], "Error listing directory: $e", now())
    end
end

function handle_list_models(handler::CoreProtocolHandler, req::ListModelsRequest)
    all_models = ModelInfo[]

    # Define providers to query with their configs
    providers = [
        (:ollama, Dict{Symbol,Any}(:baseURL => "http://localhost:11434")),
        (:openai, Dict{Symbol,Any}(:baseURL => "https://api.openai.com/v1", :apiKey => get(ENV, "OPENAI_API_KEY", ""))),
        (:chutes, Dict{Symbol,Any}(:baseURL => "https://llm.chutes.ai", :apiKey => get(ENV, "CHUTES_API_TOKEN", ""))),
        (:peercompute, Dict{Symbol,Any}()),
    ]

    for (provider_id, config) in providers
        try
            # Skip if API key required but not set
            if provider_id in [:openai, :chutes] && isempty(get(config, :apiKey, ""))
                @debug "Skipping $provider_id - no API key configured"
                continue
            end

            # Fetch models from provider
            provider_models = list_provider_models(provider_id, config)

            # Convert to ModelInfo list
            for model in provider_models
                model_name_val = FlootyAbstract.model_name(model)
                push!(all_models, ModelInfo(model_name_val, string(provider_id)))
            end

            @info "Fetched $(length(provider_models)) models from $provider_id"
        catch e
            @debug "Failed to fetch models from $provider_id" error=e
        end
    end

    # If no models fetched, return hardcoded fallback
    if isempty(all_models)
        @warn "No models fetched from any provider, using fallbacks"
        all_models = [
            ModelInfo("nemotron-3-nano:30b-cloud", "ollama"),
            ModelInfo("qwen3:4b", "ollama"),
            ModelInfo("llama3.2:3b", "ollama"),
            ModelInfo("Qwen/Qwen3-Coder-Next", "chutes"),
            ModelInfo("moonshotai/Kimi-K2.5-TEE", "chutes"),
            ModelInfo("gpt-4", "openai"),
            ModelInfo("gpt-4-turbo", "openai"),
        ]
    end

    return ListModelsResponse("models_list", "all", all_models, now())
end

function handle_save_sessions(handler::CoreProtocolHandler, req::SaveSessionsRequest, model::CoreModel)
    # Sessions are auto-saved via FlootySessions persistence
    count = length(list_sessions(model.manager))
    return SaveSessionsResponse("sessions_saved", count, now())
end

function handle_set_model(handler::CoreProtocolHandler, req::SetModelRequest, model::CoreModel)
    session = get_active_session(model.manager)
    if session === nothing
        return ErrorResponse("error", "session_not_found", "No active session", now())
    end

    agent = FlootySessions.get_active_agent(session)
    if agent !== nothing
        # Update both model and provider
        agent.model = req.model
        provider_id = Symbol(req.provider)
        agent.provider = FlootyAbstract.create_provider_instance(Val(provider_id))
        @info "Set model to $(req.model) with provider $(req.provider)"
    end

    return SetModelResponse("set_model_complete", req.session_id, req.model, req.provider, now())
end

function handle_delete_message(handler::CoreProtocolHandler, req::DeleteMessageRequest, model::CoreModel)
    session = get_active_session(model.manager)
    if session === nothing
        return ErrorResponse("error", "session_not_found", "No active session", now())
    end

    agent = FlootySessions.get_active_agent(session)
    if agent === nothing
        return ErrorResponse("error", "no_agent", "Session has no agent", now())
    end

    idx = req.message_index
    msgs = get_messages(agent.context)
    if idx < 1 || idx > length(msgs)
        return ErrorResponse("error", "invalid_index", "Message index out of range: $idx", now())
    end

    # Delete from agent context
    deleteat!(agent.context.messages, idx)

    return MessageDeletedResponse("message_deleted", req.session_id, idx, now())
end

function handle_edit_message(handler::CoreProtocolHandler, req::EditMessageRequest, model::CoreModel)
    session = get_active_session(model.manager)
    if session === nothing
        return ErrorResponse("error", "session_not_found", "No active session", now())
    end

    agent = FlootySessions.get_active_agent(session)
    if agent === nothing
        return ErrorResponse("error", "no_agent", "Session has no agent", now())
    end

    idx = req.message_index
    if idx < 1 || idx > length(agent.context.messages)
        return ErrorResponse("error", "invalid_index", "Message index out of range: $idx", now())
    end

    # Update message content
    ctx_msg = agent.context.messages[idx]
    prov = provider(agent)
    new_msg = create_message(prov, role(ctx_msg.message), req.new_content)
    agent.context.messages[idx] = FlootyContextManager.ContextMessage(new_msg, ctx_msg.timestamp, ctx_msg.metadata)

    return MessageEditedResponse("message_edited", req.session_id, idx, req.new_content, now())
end

function handle_generate_name(handler::CoreProtocolHandler, req::GenerateNameRequest, model::CoreModel)
    session = get_active_session(model.manager)
    if session === nothing
        return ErrorResponse("error", "session_not_found", "No active session", now())
    end

    agent = FlootySessions.get_active_agent(session)
    msgs = agent !== nothing ? get_messages(agent.context) : []
    first_msg = isempty(msgs) ? "" : content(first(msgs))
    name = _generate_name_from_message(first_msg)
    session.name = name

    return NameGeneratedResponse("name_generated", req.session_id, name, now())
end

function _generate_name_from_message(msg::String)::String
    words = split(msg)
    isempty(words) && return "New Session"
    name = join(words[1:min(4, length(words))], " ")
    length(name) > 30 && (name = name[1:30] * "...")
    return name
end

function handle_execute_tool(handler::CoreProtocolHandler, req::ExecuteToolRequest, model::CoreModel)
    session = get_active_session(model.manager)
    if session === nothing
        @warn "handle_execute_tool: No active session"
        return ErrorResponse("error", "session_not_found", "Session not found: $(req.session_id)", now())
    end

    pending_tools = get(session.metadata, "pending_tool_calls", nothing)
    current_idx = get(session.metadata, "current_tool_index", 1)
    @info "handle_execute_tool START" tool_call_id=req.tool_call_id[1:min(8,length(req.tool_call_id))] execute=req.execute pending_count=(pending_tools === nothing ? 0 : length(pending_tools)) current_idx=current_idx
    
    if pending_tools === nothing || isempty(pending_tools)
        @warn "handle_execute_tool: No pending tools"
        return ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, false, "No pending tool calls", now())
    end

    if current_idx > length(pending_tools)
        @warn "handle_execute_tool: Index out of range" current_idx=current_idx pending_count=length(pending_tools)
        return ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, false, "No more pending tool calls", now())
    end

    current_tool = pending_tools[current_idx]
    if current_tool["tool_call_id"] != req.tool_call_id
        @error "handle_execute_tool: ID mismatch" expected=current_tool["tool_call_id"][1:min(8,length(current_tool["tool_call_id"]))] received=req.tool_call_id[1:min(8,length(req.tool_call_id))]
        return ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, false, "Tool call ID mismatch", now())
    end

    agent = get(session.metadata, "agent", nothing)
    if agent === nothing
        @warn "handle_execute_tool: No agent"
        return ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, false, "Agent not found", now())
    end

    if req.execute
        tool_name = current_tool["tool_name"]
        args = current_tool["arguments"]

        try
            result = execute_tool(tool_name, args)
            @info "handle_execute_tool: Tool executed" tool_name=tool_name success=result.success

            args_str = join(["$k=$v" for (k, v) in args], " ")
            output = result.success ? string(result.data) : "Error: $(string(result.error))"
            tool_content = "\$ $tool_name $args_str\n$output"

            prov = provider(agent)
            tool_msg = create_message(prov, "tool", tool_content)
            FlootyAbstract.add_message!(agent.context, tool_msg)

            # Increment index and check for more tools
            session.metadata["current_tool_index"] = current_idx + 1
            @info "handle_execute_tool: Advanced to index" new_idx=(current_idx + 1) total_pending=length(pending_tools)

            # Broadcast current tool executed FIRST (before potentially sending next tool)
            # This ensures proper event ordering: complete current -> then send next
            exec_event = ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, result.success, output, now())
            @info "Broadcasting ToolExecutedResponse" tool_call_id=req.tool_call_id[1:min(8,length(req.tool_call_id))] success=result.success
            if model.active_server !== nothing && !isempty(model.active_server.connections)
                broadcast_message(model, exec_event)
                @info "ToolExecutedResponse broadcast complete"
            end

            # Send next tool call if available, otherwise continue chat
            if current_idx + 1 <= length(pending_tools)
                next_tool = pending_tools[current_idx + 1]
                @info "Preparing next tool call" next_tool_name=next_tool["tool_name"] next_tool_id=next_tool["tool_call_id"][1:min(8,length(next_tool["tool_call_id"]))]
                # Add system message for next tool (like tui.jl)
                _add_tool_request_message!(agent, next_tool["tool_name"], next_tool["arguments"])
                tool_event = ToolCallEvent(
                    "tool_call",
                    string(session.id),
                    next_tool["tool_call_id"],
                    next_tool["tool_name"],
                    Dict{String,String}(k => string(v) for (k, v) in next_tool["arguments"]),
                    now()
                )
                @info "Broadcasting next ToolCallEvent" tool_name=next_tool["tool_name"] tool_call_id=next_tool["tool_call_id"][1:min(8,length(next_tool["tool_call_id"]))] session_id=string(session.id)[1:min(8,length(string(session.id)))]
                broadcast_message(model, tool_event)
                @info "handle_execute_tool: Broadcast complete for $(next_tool["tool_name"])"
            else
                # All tools done, continue chat asynchronously
                # Return immediately so user sees tool result, then get LLM response in background
                @async _continue_after_tool(model, session, agent, model)
            end

            return exec_event
        catch e
            error_msg = "Tool execution failed: $e"
            prov = provider(agent)
            error_tool_msg = create_message(prov, "tool", error_msg)
            FlootyAbstract.add_message!(agent.context, error_tool_msg)

            # Still increment index and continue with next tool
            session.metadata["current_tool_index"] = current_idx + 1

            # Broadcast tool executed FIRST (error case), then next tool if available
            exec_event = ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, false, error_msg, now())
            if model.active_server !== nothing && !isempty(model.active_server.connections)
                broadcast_message(model, exec_event)
            end

            if current_idx + 1 <= length(pending_tools)
                next_tool = pending_tools[current_idx + 1]
                if model.active_server !== nothing && !isempty(model.active_server.connections)
                    tool_event = ToolCallEvent(
                        "tool_call",
                        string(session.id),
                        next_tool["tool_call_id"],
                        next_tool["tool_name"],
                        Dict{String,String}(k => string(v) for (k, v) in next_tool["arguments"]),
                        now()
                    )
                    broadcast_message(model, tool_event)
                end
            else
                _continue_after_tool(model, session, agent, model)
            end

            return exec_event
        end
    else
        # User denied tool execution or wants to do something else
        prov = provider(agent)
        
        # Check if user provided alternative input ("do something else")
        alternative_input = get(req.arguments, "alternative_input", "")
        isempty_alternative = isempty(strip(alternative_input))
        
        if isempty_alternative
            # Standard denial - just skip this tool
            skip_content = "\$ $(current_tool["tool_name"])\n[User cancelled tool execution]"
            skip_msg = create_message(prov, "tool", skip_content)
            FlootyAbstract.add_message!(agent.context, skip_msg)
            
            @info "handle_execute_tool: User denied tool, clearing remaining tools"
        else            # User provided alternative - clear all remaining tools and use their input
            skip_content = "\$ $(current_tool["tool_name"])\n[User chose alternative: $alternative_input]"
            skip_msg = create_message(prov, "tool", skip_content)
            FlootyAbstract.add_message!(agent.context, skip_msg)
            
            # Clear all remaining pending tools - we're taking a different path
            session.metadata["pending_tool_calls"] = Dict{String,Any}[]
            session.metadata["current_tool_index"] = 0
            
            # Add user's alternative message as a user message
            user_msg = create_message(prov, "user", alternative_input)
            FlootyAbstract.add_message!(agent.context, user_msg)
            
            @info "handle_execute_tool: User chose alternative, cleared all tools" alternative=alternative_input
            
            # Broadcast tool executed
            exec_event = ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, false, "Alternative chosen: $(first(alternative_input, 50))...", now())
            if model.active_server !== nothing && !isempty(model.active_server.connections)
                broadcast_message(model, exec_event)
            end
            
            # Continue with LLM using alternative input (async)
            @async _continue_after_tool(model, session, agent, model)
            
            return exec_event
        end

        # Increment index and check for more tools (standard denial path)
        session.metadata["current_tool_index"] = current_idx + 1

        # Broadcast tool executed for the denied tool
        exec_event = ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, false, "Cancelled by user", now())
        if model.active_server !== nothing && !isempty(model.active_server.connections)
            broadcast_message(model, exec_event)
        end

        # If standard denial with no alternative, clear remaining tools and stop
        if current_idx + 1 <= length(pending_tools)
            @info "handle_execute_tool: Clearing $(length(pending_tools) - current_idx) remaining tools due to denial"
            # Clear remaining pending tools
            session.metadata["pending_tool_calls"] = Dict{String,Any}[]
            session.metadata["current_tool_index"] = 0
        end
        
        return exec_event
    end
end

# Helper function to add tool request system message (like tui.jl)
function _add_tool_request_message!(agent, tool_name, args)
    # Check if this exact tool request was already added (deduplication)
    messages = get_messages(agent.context)
    args_str = isempty(args) ? "" : join(["$k=$v" for (k, v) in args], " ")
    cmd_str = isempty(args_str) ? "no arguments" : args_str
    
    # Check last few messages for duplicate
    check_limit = min(5, length(messages))
    for i in 1:check_limit
        idx = length(messages) - i + 1
        msg = messages[idx]
        if role(msg) == "system"
            msg_content = content(msg)
            if msg_content !== nothing &&
               (occursin(tool_name, msg_content) || occursin("tool_request_", msg_content))
                @info "_add_tool_request_message!: Skipping duplicate tool message for $tool_name"
                return
            end
        end
    end
    
    prov = provider(agent)
    if tool_name in ["write", "edit"] && haskey(args, "path")
        # Special format for write/edit tools
        path = args["path"]
        new_content = get(args, "content", "")
        old_content = ""
        if isfile(path)
            try
                old_content = read(path, String)
            catch
                old_content = ""
            end
        end
        old_lines = isempty(old_content) ? 0 : countlines(IOBuffer(old_content))
        new_lines = isempty(new_content) ? 0 : countlines(IOBuffer(new_content))
        if isempty(old_content)
            change_summary = "(new file: $new_lines lines)"
        else
            diff_lines = new_lines - old_lines
            if diff_lines > 0
                change_summary = "(+$(diff_lines) lines)"
            elseif diff_lines < 0
                change_summary = "($diff_lines lines)"
            else
                change_summary = "(modified)"
            end
        end
        tool_request_msg = """🔧 Write: $path $change_summary

   Press 'y' to allow | 'n' to deny | 'r' to remember | F7:diff"""
    else
        # Standard tool format
        args_str = isempty(args) ? "" : join(["$k=$v" for (k, v) in args], " ")
        cmd_str = isempty(args_str) ? "no arguments" : args_str
        tool_request_msg = """🔧 Tool Request: $tool_name $cmd_str

   Press 'y' to allow | 'n' to deny | 'r' to remember"""
    end
    sys_msg = create_message(prov, "system", tool_request_msg)
    FlootyAbstract.add_message!(agent.context, sys_msg)
end

function _continue_after_tool(model::CoreModel, session::Session, agent, model_ref::CoreModel)
    try
        # Continue conversation with LLM
        # Capture the response and check for more tool calls (like tui.jl)
        response = FlootyAbstract.chat(agent, ""; stream=false, auto_tools=false)

        @info "_continue_after_tool: chat returned" response_type=typeof(response)

        if response !== nothing && response_has_tool_calls(response)
            tcs = tool_calls(response_message(response))
            @info "_continue_after_tool: checking for more tool calls" has_tool_calls=(tcs !== nothing && !isempty(tcs))

            if tcs !== nothing && !isempty(tcs)
                @info "_continue_after_tool: More tool calls detected, processing..."

                pending_tools = Dict{String,Any}[]
                for tc in tcs
                    tool_call_id = string(uuid4())
                    tool_name = call_name(tc)
                    args = call_arguments(tc)
                    args_dict = args === nothing ? Dict{String,Any}() : args

                    push!(pending_tools, Dict(
                        "tool_call_id" => tool_call_id,
                        "tool_name" => tool_name,
                        "arguments" => args_dict
                    ))
                end

                session.metadata["pending_tool_calls"] = pending_tools
                session.metadata["current_tool_index"] = 1

                first_tool = pending_tools[1]
                _add_tool_request_message!(agent, first_tool["tool_name"], first_tool["arguments"])

                tool_event = ToolCallEvent(
                    "tool_call",
                    string(session.id),
                    first_tool["tool_call_id"],
                    first_tool["tool_name"],
                    Dict{String,String}(k => string(v) for (k, v) in first_tool["arguments"]),
                    now()
                )
                broadcast_message(model, tool_event)
                @info "_continue_after_tool: Broadcast ToolCallEvent for $(first_tool["tool_name"])"

                return
            end
        end

        # No more tool calls - send the response to all clients
        messages = get_messages(agent.context)
        if isempty(messages)
            return
        end

        last_msg = last(messages)
        msg_content = content(last_msg)
        msg_content = msg_content === nothing ? "" : msg_content

        broadcast_message(model, StreamChunkEvent("stream_chunk", msg_content, string(session.id), now()))
        broadcast_message(model, StreamCompleteEvent("stream_complete", string(session.id), msg_content, now()))

    catch e
        @error "_continue_after_tool error" error=e
        error_msg = "Error after tool: $e"
        if model.active_server !== nothing && !isempty(model.active_server.connections)
            FlootyAbstract.send_message(model, StreamCompleteEvent("stream_complete", string(session.id), error_msg, now()))
        end
    end
end

function handle_edit_and_regenerate(handler::CoreProtocolHandler, req::EditAndRegenerateRequest, model::CoreModel)
    session = get_active_session(model.manager)
    if session === nothing
        return ErrorResponse("error", "session_not_found", "Session not found: $(req.session_id)", now())
    end

    agent = FlootySessions.get_active_agent(session)
    if agent === nothing
        return ErrorResponse("error", "no_agent", "Session has no agent", now())
    end

    idx = req.message_index
    if idx < 1 || idx > length(agent.context.messages)
        return ErrorResponse("error", "invalid_index", "Message index out of range: $idx", now())
    end

    # Truncate history
    resize!(agent.context.messages, idx - 1)

    # Add edited message and regenerate
    FlootyAbstract.chat(agent, req.new_content; stream=false, auto_tools=false)

    # Trigger streaming
    if model.active_server !== nothing && !isempty(model.active_server.connections)
        @async _stream_response(model, session, agent, model)
    end

    return EditAndRegenerateResponse("edit_and_regenerate_complete", req.session_id, idx, now())
end

function run_server(; host::String="0.0.0.0", port::Int=8081, name::String="flooty-core", 
                    enable_bootstrap::Bool=false, enable_peer::Bool=false,
                    p2p_provider::String="peercompute", use_both::Bool=false)
    println("="^60)
    println("FlootyCore Server")
    println("="^60)
    
    # ── Start P2P Provider(s) ──
    # --bootstrap: starts bootstrap node + peer (provider/host mode)
    # --peer: starts peer only (discovers existing bootstrap)
    # p2p_provider: "peercompute" (Go), "barelibp2p" (Julia), or "both"
    if enable_bootstrap || enable_peer
        # 1. Start PeerCompute (Go) if requested
        if p2p_provider in ["peercompute", "both"] || use_both
            try
                pc = FlootyAbstract.create_provider_instance(:peercompute;
                    config=Dict{Symbol,Any}(:bootstrap_node => enable_bootstrap))
                started = start_provider(pc)
                
                if started
                    println("PeerCompute [Go]: ENABLED ($(enable_bootstrap ? "bootstrap+peer" : "peer"))")
                else
                    println("PeerCompute [Go]: FAILED")
                end
            catch e
                println("PeerCompute [Go]: ERROR ($e)")
            end
        end
        
        # 2. Start BareLibP2P (Julia) if requested
        if p2p_provider in ["barelibp2p", "julia"] || use_both
            try
                # Use different ports to avoid conflict with Go provider
                bl_p2p_port = get(ENV, "BARELIBP2P_P2P_PORT", use_both ? "4003" : "4001")
                bl_api_port = get(ENV, "BARELIBP2P_API_PORT", use_both ? "5003" : "5001")
                
                bl = FlootyAbstract.create_provider_instance(:barelibp2p;
                    config=Dict{Symbol,Any}(
                        :bootstrap_node => enable_bootstrap,
                        :p2p_port => parse(Int, bl_p2p_port),
                        :api_port => parse(Int, bl_api_port)
                    ))
                started = start_provider(bl)
                
                if started
                    println("BareLibP2P [Julia]: ENABLED ($(enable_bootstrap ? "bootstrap+peer" : "peer"), port=$bl_p2p_port)")
                else
                    println("BareLibP2P [Julia]: FAILED")
                end
            catch e
                println("BareLibP2P [Julia]: ERROR ($e)")
            end
        end
        
        println("-"^60)
    end
    
    # Auto-start NamedPort proxy if not running
    if !NamedPorts.is_proxy_running()
        @info "Starting NamedPort proxy..."
        @async NamedPorts.start_proxy()
        sleep(1)
    end
    
    # NamedPorts requires port in 4000-4999 range for app ports
    # Find a free port in that range if user port is outside
    actual_port = port
    if port < 4000 || port > 4999
        actual_port = NamedPorts.find_free_port(4000, 4999)
        if port != 8081  # Only warn if user explicitly set a port
            @warn "Port $port outside NamedPorts range (4000-4999), using $actual_port instead"
        end
    end
    
    # Register with NamedPorts for stable URL
    state_dir = NamedPorts.resolve_state_dir(NamedPorts.DEFAULT_PROXY_PORT)
    NamedPorts.ensure_state_dir(state_dir)
    store = NamedPorts.RouteStore(state_dir)
    NamedPorts.add_route!(store, name, actual_port, getpid())
    
    println("NamedPort: ws://$(name).localhost:1355")
    println("Direct:    ws://$(host):$(actual_port)")
    println("PID:       $(getpid())")
    println("Started:   $(now())")
    println("="^60)

    model = get_model()

    handler = CoreProtocolHandler()
    server = WebSocketServer(handler; host=host, port=actual_port)
    model.active_server = server
    start_server!(server)

    println()
    println("Server is running. Press Ctrl+C to stop.")
    println("Connect FlootyApp to: ws://$(name).localhost:1355")
    println()

    try
        while server.running
            sleep(1)
        end
    catch e
        if e isa InterruptException
            println("\nShutting down...")
        else
            rethrow()
        end
    finally
        # ── Stop P2P Providers ──
        # Stop PeerCompute (Go) if running
        try
            pc = FlootyStreams.GLOBAL_PROVIDER[]
            if pc !== nothing && pc.node_running
                stop_provider(pc)
                println("PeerCompute [Go]: Stopped")
            end
        catch e
            @warn "Error stopping PeerCompute [Go]" error=e
        end
        
        # Stop BareLibP2P (Julia) if running
        try
            bl = FlootyStreams.GLOBAL_BARELIBP2P_PROVIDER[]
            if bl !== nothing && bl.node_running
                FlootyStreams.stop_provider(bl)
                println("BareLibP2P [Julia]: Stopped")
            end
        catch e
            @warn "Error stopping BareLibP2P [Julia]" error=e
        end
        
        stop_server!(server)
        NamedPorts.remove_route!(store, name)
        println("Server stopped.")
    end
end

function (@main)(ARGS)
    if isempty(ARGS) || ARGS == [""]
        println("FlootyCore Server")
        println()
        println("Usage: julia -m FlootyCore [options]")
        println()
        println("Options:")
        println("  --host HOST         Bind address (default: 0.0.0.0)")
        println("  --port PORT         Port number (default: 8081)")
        println("  --log-level LEVEL   Logging level: debug, info, warn, error (default: info)")
        println("  --bootstrap         Start PeerCompute as bootstrap + peer (provider)")
        println("  --peer              Start PeerCompute as peer only (discovers bootstrap)")
        println("  --help, -h          Show this help")
        return
    end

    host = "0.0.0.0"
    port = 8081
    log_level = "info"
    bootstrap_enable = false
    peer_enable = false

    i = 1
    while i <= length(ARGS)
        if ARGS[i] == "--host" && i + 1 <= length(ARGS)
            host = ARGS[i+1]
            i += 2
        elseif ARGS[i] == "--port" && i + 1 <= length(ARGS)
            port = parse(Int, ARGS[i+1])
            i += 2
        elseif ARGS[i] == "--log-level" && i + 1 <= length(ARGS)
            log_level = lowercase(ARGS[i+1])
            i += 2
        elseif ARGS[i] == "--bootstrap"
            bootstrap_enable = true
            i += 1
        elseif ARGS[i] == "--peer"
            peer_enable = true
            i += 1
        elseif ARGS[i] == "--help" || ARGS[i] == "-h"
            println("FlootyCore Server")
            println()
            println("Usage: julia -m FlootyCore [options]")
            println()
            println("Options:")
            println("  --host HOST         Bind address (default: 0.0.0.0)")
            println("  --port PORT         Port number (default: 8081)")
            println("  --log-level LEVEL   Logging level: debug, info, warn, error (default: info)")
            println("  --bootstrap         Start PeerCompute as bootstrap + peer (provider)")
            println("  --peer              Start PeerCompute as peer only (discovers bootstrap)")
            println("  --help, -h          Show this help")
            return
        else
            i += 1
        end
    end

    level = get(
        Dict("debug" => Base.CoreLogging.Debug, "info" => Base.CoreLogging.Info, "warn" => Base.CoreLogging.Warn, "error" => Base.CoreLogging.Error),
        log_level,
        Base.CoreLogging.Info
    )
    Base.CoreLogging.global_logger(Base.CoreLogging.ConsoleLogger(stderr, level))

    run_server(host=host, port=port, enable_bootstrap=bootstrap_enable, enable_peer=peer_enable)
end

end # module FlootyCore
