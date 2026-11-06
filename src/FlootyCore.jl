module FlootyCore

using Dates
using UUIDs
using JSON3
using Logging

# Log level is now controlled by the --log-level CLI option.
# Default is "warn" for clean output; use --log-level debug for full diagnostics.

using FlootyAbstract
using FlootyAbstract: create_message, content, AbstractFlootyError, AbstractMessage, provider, list_provider_models, context, tools, create_agent, call_name, call_arguments, execute_tool, response_message, response_has_tool_calls

using FlootyAgents
using FlootySessions
using FlootySessions: Session, SessionManager, session_tools, list_default_tools, create_session!, set_active_session!, get_active_session, get_session, list_sessions, close_session!, get_messages, add_message!, get_full_history

using FlootyWebSockets
using FlootyWebSockets: WebSocketServer, start_server!, stop_server!, SessionInfo, ListModelsRequest, ListModelsResponse, ModelInfo, StreamChunkEvent, StreamCompleteEvent, SaveSessionsRequest, SaveSessionsResponse, SetModelRequest, SetModelResponse, DeleteMessageRequest, EditMessageRequest, GenerateNameRequest, ExecuteToolRequest, EditAndRegenerateRequest, MessageDeletedResponse, MessageEditedResponse, NameGeneratedResponse, ToolExecutedResponse, EditAndRegenerateResponse, ToolCallEvent, MessageItem, ListFilesRequest, ListFilesResponse, FileInfo, SetWorkspaceRequest, WorkspaceSetResponse

using FlootyBase
using FlootyStreams
import FlootyHub
using HTTP
using JSON3
using NamedPorts
using Sockets

# Bootstrap.jl removed — bootstrap logic is now in FlootyStreams/PeerCompute

include("node.jl")
include("httpapi.jl")

export ServerConfig, run_server
export CoreProtocolHandler, CoreModel
export NodeConfig, NodeService, start_node!, stop_node!, node_status, node_models,
       node_http_handler, join_network!, start_share!, stop_share!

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

# Lock for serializing process-global cd() in handle_set_workspace
const workspace_lock = ReentrantLock()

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
        return handle_interrupt(handler, msg, model)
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
    elseif msg isa SetWorkspaceRequest
        return handle_set_workspace(handler, msg)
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

function _poolside_config()::Dict{Symbol,Any}
    Dict{Symbol,Any}(
        :baseURL => get(ENV, "FLOOTY_INFERENCE_URL", "https://inference.poolside.ai/v1"),
        :apiKey => get(ENV, "POOLSIDE_API_KEY", get(ENV, "OPENAI_API_KEY", "")),
        :timeout => 120,
    )
end

function _provider_config(provider_sym::Symbol)::Dict{Symbol,Any}
    if provider_sym == :openai
        return _poolside_config()
    end
    if provider_sym == :knotcompute
        return Dict{Symbol,Any}(:wrapped => OllamaProvider())
    end
    return Dict{Symbol,Any}()
end

function handle_create_session(handler::CoreProtocolHandler, req::CreateSessionRequest, model::CoreModel)
    # Use default provider/model if not specified
    provider_str = isempty(req.provider) ? "openai" : req.provider
    provider_sym = Symbol(provider_str)
    model_name = isempty(req.model) ? "poolside/laguna-s-2.1" : req.model

    prov = FlootyAbstract.create_provider_instance(provider_sym; config=_provider_config(provider_sym))
    session_tools = list_default_tools()
    built_tools = try
        [FlootyAbstract.build_tool(t, prov) for t in session_tools]
    catch e
        @warn "Failed to build tools, continuing without tools" error=e
        []
    end
    agent = Agent("Assistant", prov; model=model_name, tools=built_tools)
    session = create_session!(model.manager, req.name; root_agent=agent)
    set_active_session!(model.manager, session.id)

    # Store the model name in session
    session.metadata["model"] = model_name
    session.metadata["provider"] = provider_str

    return SessionCreatedResponse(
        "session_created",
        string(session.id),
        session.name,
        provider_str,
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
        provider = get(s.metadata, "provider", "openai")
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

        # Run chat + streaming asynchronously so we don't block the WebSocket handler
        # (prevents connection timeout for long LLM calls)
        agent_task = @async begin
            try
                result = if isa(req.attachments, Vector) && !isempty(req.attachments)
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

                @info "handle_send_message: chat complete" has_result=(result !== nothing)

                if result !== nothing && model.active_server !== nothing && !isempty(model.active_server.connections)
                    _stream_response(model, session, agent)
                end
            catch e
                @error "handle_send_message: chat failed" error=e
                error_msg = "Error: $(sprint(showerror, e))"
                prov = provider(agent)
                error_tool_msg = create_message(prov, "tool", error_msg)
                FlootyAbstract.add_message!(agent.context, error_tool_msg)
                # Broadcast stream-complete with error content so all clients see the failure
                if model.active_server !== nothing && !isempty(model.active_server.connections)
                    broadcast_message(model, StreamCompleteEvent("stream_complete", string(session.id), error_msg, now()))
                end
            end
        end
        # Store the task so it can be interrupted
        session.metadata["agent_task"] = agent_task

        # Return ack immediately so the WebSocket handler is freed
        return MessageAckResponse("message_ack", string(session.id), now())
    catch e
        return ErrorResponse("error", "invalid_session_id", "Invalid session ID: $(e)", now())
    end
end

function _stream_response(model::CoreModel, session::Session, agent)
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
        if agent !== nothing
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

function handle_interrupt(handler::CoreProtocolHandler, req::InterruptRequest, model::CoreModel)
    # Cancel any running agent task for the active session
    session = get_active_session(model.manager)
    if session !== nothing
        task = get(session.metadata, "agent_task", nothing)
        if task !== nothing && !istaskdone(task) && !istaskfailed(task)
            try
                schedule(task, InterruptException())
                @info "handle_interrupt: cancelled agent task"
            catch e
                @warn "handle_interrupt: failed to cancel task" error=e
            end
        end
        # Clear pending tools
        session.metadata["pending_tool_calls"] = Dict{String,Any}[]
        session.metadata["current_tool_index"] = 0
    end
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

function handle_set_workspace(handler::CoreProtocolHandler, req::SetWorkspaceRequest)
    try
        path = req.path
        if isempty(path) || !isdir(path)
            return WorkspaceSetResponse("workspace_set", req.path, "Not a directory: $path", now())
        end
        # cd is process-global — use a lock to avoid racing with other handlers
        lock(workspace_lock) do
            cd(path)
        end
        @info "Workspace changed" path=path
        return WorkspaceSetResponse("workspace_set", path, nothing, now())
    catch e
        return WorkspaceSetResponse("workspace_set", req.path, "Error setting workspace: $e", now())
    end
end

function handle_list_models(handler::CoreProtocolHandler, req::ListModelsRequest)
    all_models = ModelInfo[]

    # Define providers to query
    # Only query P2P providers if they're actually running
    providers = [
        (:ollama, Dict{Symbol,Any}(:baseURL => "http://localhost:11434")),
        (:openai, Dict{Symbol,Any}(:baseURL => "https://inference.poolside.ai/v1", :apiKey => get(ENV, "POOLSIDE_API_KEY", get(ENV, "OPENAI_API_KEY", "")), :timeout => 120)),
        (:chutes, Dict{Symbol,Any}(:baseURL => "https://llm.chutes.ai", :apiKey => get(ENV, "CHUTES_API_TOKEN", ""))),
    ]
    
    # Add PeerCompute only if it's running
    pc = FlootyStreams.GLOBAL_PROVIDER[]
    if pc !== nothing && pc.node_running
        push!(providers, (:peercompute, Dict{Symbol,Any}()))
        @info "Including PeerCompute in model discovery"
    else
        @info "PeerCompute not running" provider_exists=(pc !== nothing) node_running=(pc !== nothing ? pc.node_running : false)
    end
    
    # Add KnotCompute only if it's running
    kc = FlootyStreams.GLOBAL_KNOTCOMPUTE_PROVIDER[]
    if kc !== nothing && kc.nodeRunning
        push!(providers, (:knotcompute, Dict{Symbol,Any}()))
        @info "Including KnotCompute in model discovery"
    else
        @info "KnotCompute not running" provider_exists=(kc !== nothing) node_running=(kc !== nothing ? kc.nodeRunning : false)
    end
    
    # Add BareLibP2P only if it's running
    bl = FlootyStreams.GLOBAL_BARELIBP2P_PROVIDER[]
    if bl !== nothing && bl.node_running
        push!(providers, (:barelibp2p, Dict{Symbol,Any}()))
        @info "Including BareLibP2P in model discovery"
    else
        @info "BareLibP2P not running" provider_exists=(bl !== nothing) node_running=(bl !== nothing ? bl.node_running : false)
    end
    
    @info "Providers to query" providers=[p[1] for p in providers]

    for (provider_id, config) in providers
        @info "Querying provider" provider=provider_id
        try
            # Skip if API key required but not set
            if provider_id in [:openai, :chutes] && isempty(get(config, :apiKey, ""))
                @debug "Skipping $provider_id - no API key configured"
                continue
            end

            # Fetch models from provider
            provider_models = list_provider_models(provider_id, config)
            @info "Raw models from $provider_id" count=length(provider_models) types=[typeof(m) for m in provider_models]

            # Convert to ModelInfo list
            for model in provider_models
                model_name_val = FlootyAbstract.model_name(model)
                @debug "Converting model" name=model_name_val type=typeof(model)
                push!(all_models, ModelInfo(model_name_val, string(provider_id)))
            end

            @info "Fetched $(length(provider_models)) models from $provider_id"
        catch e
            @error "Failed to fetch models from $provider_id" error=e
        end
    end

    # No fallback — return whatever was actually fetched

    return ListModelsResponse("models_list", "all", all_models, now())
end

function handle_save_sessions(handler::CoreProtocolHandler, req::SaveSessionsRequest, model::CoreModel)
    # Sessions are auto-saved via FlootySessions persistence
    count = length(list_sessions(model.manager))
    return SaveSessionsResponse("sessions_saved", count, now())
end

function handle_set_model(handler::CoreProtocolHandler, req::SetModelRequest, model::CoreModel)
    session_id = UUID(req.session_id)
    session = get_session(model.manager, session_id)
    if session === nothing
        return ErrorResponse("error", "session_not_found", "Session not found: $(req.session_id)", now())
    end

    agent = FlootySessions.get_active_agent(session)
    if agent !== nothing
        # Update both model and provider
        agent.model = req.model
        provider_id = Symbol(req.provider)
        agent.provider = FlootyAbstract.create_provider_instance(Val(provider_id); config=_provider_config(provider_id))
        
        # Store original provider type for BareLibP2P models
        # Format: "model_name:original_provider" or just track separately
        if provider_id == :barelibp2p
            # For now, we need to look up the original provider from the model list
            # This is a workaround - ideally the UI would send both
            session.metadata["barelibp2p_model"] = req.model
            @info "Set BareLibP2P model" model=req.model original_provider="unknown - will be looked up"
        end
        
        @info "Set model to $(req.model) with provider $(req.provider)"
    end

    return SetModelResponse("set_model_complete", req.session_id, req.model, req.provider, now())
end

function handle_delete_message(handler::CoreProtocolHandler, req::DeleteMessageRequest, model::CoreModel)
    session_id = UUID(req.session_id)
    session = get_session(model.manager, session_id)
    if session === nothing
        return ErrorResponse("error", "session_not_found", "Session not found: $(req.session_id)", now())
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
    session_id = UUID(req.session_id)
    session = get_session(model.manager, session_id)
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

    # Update message content
    ctx_msg = agent.context.messages[idx]
    prov = provider(agent)
    new_msg = create_message(prov, role(ctx_msg.message), req.new_content)
    agent.context.messages[idx] = FlootyContextManager.ContextMessage(new_msg, ctx_msg.timestamp, ctx_msg.metadata)

    return MessageEditedResponse("message_edited", req.session_id, idx, req.new_content, now())
end

function handle_generate_name(handler::CoreProtocolHandler, req::GenerateNameRequest, model::CoreModel)
    session_id = UUID(req.session_id)
    session = get_session(model.manager, session_id)
    if session === nothing
        return ErrorResponse("error", "session_not_found", "Session not found: $(req.session_id)", now())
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
    session_id = UUID(req.session_id)
    session = get_session(model.manager, session_id)
    if session === nothing
        @warn "handle_execute_tool: Session not found"
        return ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, false, "Session not found: $(req.session_id)", now())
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

    # ── Helper: broadcast to OTHER clients but NOT the requesting one ──
    # The requesting client already receives the return value via handle_client!.
    # Broadcasting to it too causes duplicate events that corrupt the client queue.
    requesting_conn_id = handler.current_connection !== nothing ? handler.current_connection.id : nothing

    function broadcast_to_others(msg)
        if model.active_server !== nothing && !isempty(model.active_server.connections)
            for (cid, conn) in model.active_server.connections
                if cid != requesting_conn_id
                    try FlootyAbstract.send_message(conn, msg) catch _ end
                end
            end
        end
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
            tool_msg = create_message(prov, "tool", tool_content; tool_name=tool_name)
            FlootyAbstract.add_message!(agent.context, tool_msg)

            # Increment index and check for more tools
            session.metadata["current_tool_index"] = current_idx + 1
            @info "handle_execute_tool: Advanced to index" new_idx=(current_idx + 1) total_pending=length(pending_tools)

            # Build the ToolExecutedResponse (returned directly to requesting client)
            exec_event = ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, result.success, output, now())

            # Broadcast tool_executed to OTHER clients only (requesting client gets it via return value)
            @info "Broadcasting ToolExecutedResponse to other clients" tool_call_id=req.tool_call_id[1:min(8,length(req.tool_call_id))] success=result.success
            broadcast_to_others(exec_event)

            # Send next tool call if available, otherwise continue chat
            if current_idx + 1 <= length(pending_tools)
                next_tool = pending_tools[current_idx + 1]
                @info "Preparing next tool call" next_tool_name=next_tool["tool_name"] next_tool_id=next_tool["tool_call_id"][1:min(8,length(next_tool["tool_call_id"]))]
                _add_tool_request_message!(agent, next_tool["tool_name"], next_tool["arguments"])
                tool_event = ToolCallEvent(
                    "tool_call",
                    string(session.id),
                    next_tool["tool_call_id"],
                    next_tool["tool_name"],
                    Dict{String,String}(k => string(v) for (k, v) in next_tool["arguments"]),
                    now()
                )
                # Broadcast next tool_call to ALL clients (important: all clients need to see it)
                broadcast_message(model, tool_event)
                @info "handle_execute_tool: Broadcast complete for $(next_tool["tool_name"])"
            else
                @async _continue_after_tool(model, session, agent)
            end

            return exec_event
        catch e
            error_msg = "Tool execution failed: $e"
            prov = provider(agent)
            error_tool_msg = create_message(prov, "tool", error_msg; tool_name=tool_name)
            FlootyAbstract.add_message!(agent.context, error_tool_msg)

            session.metadata["current_tool_index"] = current_idx + 1

            exec_event = ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, false, error_msg, now())
            broadcast_to_others(exec_event)

            if current_idx + 1 <= length(pending_tools)
                next_tool = pending_tools[current_idx + 1]
                tool_event = ToolCallEvent(
                    "tool_call",
                    string(session.id),
                    next_tool["tool_call_id"],
                    next_tool["tool_name"],
                    Dict{String,String}(k => string(v) for (k, v) in next_tool["arguments"]),
                    now()
                )
                broadcast_message(model, tool_event)
            else
                _continue_after_tool(model, session, agent)
            end

            return exec_event
        end
    else
        # ── User denied tool execution or wants to do something else ──
        prov = provider(agent)
        
        alternative_input = get(req.arguments, "alternative_input", "")
        isempty_alternative = isempty(strip(alternative_input))
        
        if isempty_alternative
            skip_content = "\$ $(current_tool["tool_name"])\n[User cancelled tool execution]"
            skip_msg = create_message(prov, "tool", skip_content; tool_name=current_tool["tool_name"])
            FlootyAbstract.add_message!(agent.context, skip_msg)
            
            @info "handle_execute_tool: User denied tool, clearing remaining tools"
        else
            skip_content = "\$ $(current_tool["tool_name"])\n[User chose alternative: $alternative_input]"
            skip_msg = create_message(prov, "tool", skip_content; tool_name=current_tool["tool_name"])
            FlootyAbstract.add_message!(agent.context, skip_msg)
            
            session.metadata["pending_tool_calls"] = Dict{String,Any}[]
            session.metadata["current_tool_index"] = 0
            
            user_msg = create_message(prov, "user", alternative_input)
            FlootyAbstract.add_message!(agent.context, user_msg)
            
            @info "handle_execute_tool: User chose alternative, cleared all tools" alternative=alternative_input
            
            exec_event = ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, false, "Alternative chosen: $(first(alternative_input, 50))...", now())
            broadcast_to_others(exec_event)
            
            @async _continue_after_tool(model, session, agent)
            
            return exec_event
        end

        session.metadata["current_tool_index"] = current_idx + 1

        exec_event = ToolExecutedResponse("tool_executed", req.session_id, req.tool_call_id, false, "Cancelled by user", now())
        broadcast_to_others(exec_event)

        if current_idx + 1 <= length(pending_tools)
            @info "handle_execute_tool: Clearing $(length(pending_tools) - current_idx) remaining tools due to denial"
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
        # Standard tool format - function call style
        if isempty(args)
            func_str = "$tool_name()"
        else
            args_str = join(["$k=$(repr(v))" for (k, v) in args], ", ")
            func_str = "$tool_name($args_str)"
        end
        tool_request_msg = """🔧 $func_str

   Press 'y' to allow | 'n' to deny | 'r' to remember"""
    end
    sys_msg = create_message(prov, "system", tool_request_msg)
    FlootyAbstract.add_message!(agent.context, sys_msg)
end

function _continue_after_tool(model::CoreModel, session::Session, agent)
    try
        # Continue conversation with LLM - call chat_stream directly to avoid
        # injecting an empty user message into the context.
        # The context already has: user msg → assistant (tool_calls) → tool results
        # Ollama expects this exact sequence, not a spurious empty user message.
        messages = get_messages(agent.context)
        response = FlootyAbstract.chat_stream(provider(agent), agent.model, messages,
                                               false, nothing, nothing, agent.tools)

        # Handle streaming response (Channel) - shouldn't happen with stream=false
        if response isa Channel
            @warn "_continue_after_tool: Unexpected streaming response, converting to non-streaming"
            collected = []
            for chunk in response
                push!(collected, chunk)
            end
            response = isempty(collected) ? nothing : last(collected)
        end

        if response === nothing || response isa AbstractFlootyError
            @warn "_continue_after_tool: No valid response from LLM" response=response
            broadcast_message(model, StreamCompleteEvent("stream_complete", string(session.id), "", now()))
            return
        end

        # Add the assistant response message to context (normally done by _do_chat)
        resp_msg = response_message(response)
        msg_content = content(resp_msg)
        has_tc = response_has_tool_calls(response)
        if (msg_content !== nothing && !isempty(msg_content)) || has_tc
            FlootyAbstract.add_message!(agent.context, resp_msg)
            @info "_continue_after_tool: Added assistant response to context" has_content=(msg_content !== nothing && !isempty(msg_content)) has_tool_calls=has_tc
        end

        if has_tc
            tcs = tool_calls(resp_msg)
            @info "_continue_after_tool: More tool calls detected, processing..." tool_calls_count=(tcs === nothing ? 0 : length(tcs))

            if tcs !== nothing && !isempty(tcs)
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

        # No more tool calls - stream the response content
        msg_content = msg_content === nothing ? "" : msg_content

        broadcast_message(model, StreamChunkEvent("stream_chunk", msg_content, string(session.id), now()))
        broadcast_message(model, StreamCompleteEvent("stream_complete", string(session.id), msg_content, now()))

    catch e
        @error "_continue_after_tool error" error=e
        error_msg = "Error after tool: $e"
        if model.active_server !== nothing && !isempty(model.active_server.connections)
            broadcast_message(model, StreamCompleteEvent("stream_complete", string(session.id), error_msg, now()))
        end
    end
end

function handle_edit_and_regenerate(handler::CoreProtocolHandler, req::EditAndRegenerateRequest, model::CoreModel)
    session_id = UUID(req.session_id)
    session = get_session(model.manager, session_id)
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

    # Truncate history up to the edited message
    resize!(agent.context.messages, idx - 1)

    # Run chat + streaming asynchronously so we don't block the WebSocket handler
    agent_task = @async begin
        try
            result = FlootyAbstract.chat(agent, req.new_content; stream=false, auto_tools=false)
            @info "handle_edit_and_regenerate: chat complete" has_result=(result !== nothing)
            if result !== nothing && model.active_server !== nothing && !isempty(model.active_server.connections)
                _stream_response(model, session, agent)
            end
        catch e
            @error "handle_edit_and_regenerate: chat failed" error=e
            prov = provider(agent)
            error_tool_msg = create_message(prov, "tool", "Edit-and-regenerate failed: $e")
            FlootyAbstract.add_message!(agent.context, error_tool_msg)
            if model.active_server !== nothing && !isempty(model.active_server.connections)
                broadcast_message(model, StreamCompleteEvent("stream_complete", string(session.id), "", now()))
            end
        end
    end

    # Store the task so it can be interrupted
    session.metadata["agent_task"] = agent_task

    # Return immediately so the WebSocket handler is freed
    return EditAndRegenerateResponse("edit_and_regenerate_complete", req.session_id, idx, now())
end

function run_server(; host::String="0.0.0.0", port::Int=8081, name::String="flooty-core", 
                    enable_bootstrap::Bool=false, enable_peer::Bool=false,
                    p2p_provider::String="peercompute", use_both::Bool=false,
                    bootstrap_addr::String="",
                    enable_nat::Bool=true, enable_relay::Bool=true,
                    enable_hole_punching::Bool=true, enable_mdns::Bool=true)
    println("="^60)
    println("FlootyCore Server")
    println("="^60)
    
    # Warn if a P2P provider is selected but neither --bootstrap nor --peer is set
    if p2p_provider != "peercompute" && !enable_bootstrap && !enable_peer
        @warn "P2P provider '$p2p_provider' selected but neither --bootstrap nor --peer specified."
        @warn "Add --bootstrap (to run as bootstrap+peer) or --peer (to connect to existing bootstrap)."
        @warn "Use --no-p2p to suppress this warning and run web UI only."
    end
    
    # ── Start P2P Provider(s) ──
    # --bootstrap: starts bootstrap node + peer (provider/host mode)
    # --peer: starts peer only (discovers existing bootstrap)
    # p2p_provider: "peercompute" (Go), "barelibp2p" (Julia), "knotcompute" (Rust), or "both"
    if enable_bootstrap || enable_peer
        # 1. Start PeerCompute (Go) if requested
        if p2p_provider in ["peercompute", "both"] || use_both
            try
                # Create OllamaProvider to delegate to for message handling
                ollama_provider = OllamaProvider()
                pc_config = Dict{Symbol,Any}(
                    :bootstrap_node => enable_bootstrap,
                    :bootstrap_peers => isempty(bootstrap_addr) ? String[] : [bootstrap_addr],
                    :wrapped => ollama_provider,
                    :enable_nat => enable_nat,
                    :enable_relay => enable_relay,
                    :enable_hole_punching => enable_hole_punching,
                    :enable_mdns => enable_mdns
                )
                pc = FlootyAbstract.create_provider_instance(:peercompute; config=pc_config)

                # Allocate free ports via NamedPorts before starting the node.
                # This centralizes port management in FlootyCore (daemon) so that
                # any number of FlootyApp-like applications can connect to stable URLs.
                pc.p2p_port = NamedPorts.find_free_port(pc.p2p_port, pc.p2p_port + 100)
                pc.api_port = NamedPorts.find_free_port(pc.api_port, pc.api_port + 100)

                # Register inference endpoint with NamedPorts for stable URL access.
                # FlootyApp can connect to http://peercompute-inference.localhost:1355
                # instead of remembering the actual port.
                try
                    if !NamedPorts.is_proxy_running()
                        @async NamedPorts.start_proxy()
                        sleep(1)
                    end
                    state_dir = NamedPorts.resolve_state_dir(NamedPorts.DEFAULT_PROXY_PORT)
                    NamedPorts.ensure_state_dir(state_dir)
                    store = NamedPorts.RouteStore(state_dir)
                    NamedPorts.add_route!(store, "peercompute-inference", pc.api_port, getpid())
                    println("NamedPort: http://peercompute-inference.localhost:$(NamedPorts.DEFAULT_PROXY_PORT)")
                catch e
                    @warn "Could not register NamedPort route" error=e
                end

                started = start_provider(pc)

                if started
                    # Set the Go node to forward inference via NamedPorts proxy URL
                    # so that the P2P node uses the stable URL instead of raw port
                    try
                        FlootyAbstract.set_inference_api_url(pc, "http://peercompute-inference.localhost:$(NamedPorts.DEFAULT_PROXY_PORT)/inference")
                        println("PeerCompute [Go]: API URL set to NamedPorts proxy")
                    catch e
                        @warn "Could not set NamedPorts API URL" error=e
                    end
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
                
                # Bootstrap mode: also create local OllamaProvider to serve models
                local_provider = enable_bootstrap ? OllamaProvider() : nothing
                
                bl = FlootyAbstract.create_provider_instance(:barelibp2p;
                    config=Dict{Symbol,Any}(
                        :bootstrap_node => enable_bootstrap,
                        :p2p_port => parse(Int, bl_p2p_port),
                        :api_port => parse(Int, bl_api_port),
                        :local_provider => local_provider
                    ))
                started = start_provider(bl)
                
                if started
                    println("BareLibP2P [Julia]: ENABLED ($(enable_bootstrap ? "bootstrap+peer+server" : "peer"), port=$bl_p2p_port)")
                else
                    println("BareLibP2P [Julia]: FAILED")
                end
            catch e
                println("BareLibP2P [Julia]: ERROR ($e)")
            end
        end
        
        # 3. Start KnotCompute (Rust/iroh) if requested
        if p2p_provider in ["knotcompute", "knot", "both"] || use_both
            try
                ollama_provider = OllamaProvider()
                kc_config = Dict{Symbol,Any}(
                    :bootstrap_node => enable_bootstrap,
                    :bootstrap_peers => isempty(bootstrap_addr) ? String[] : [bootstrap_addr],
                    :wrapped => ollama_provider,
                )
                kc = FlootyAbstract.create_provider_instance(:knotcompute; config=kc_config)
                
                # Allocate free ports via NamedPorts before starting the node
                kc.p2pPort = NamedPorts.find_free_port(kc.p2pPort, kc.p2pPort + 100)
                kc.apiPort = NamedPorts.find_free_port(kc.apiPort, kc.apiPort + 100)
                
                # Register inference endpoint with NamedPorts for stable URL access
                try
                    if !NamedPorts.is_proxy_running()
                        @async NamedPorts.start_proxy()
                        sleep(1)
                    end
                    state_dir = NamedPorts.resolve_state_dir(NamedPorts.DEFAULT_PROXY_PORT)
                    NamedPorts.ensure_state_dir(state_dir)
                    store = NamedPorts.RouteStore(state_dir)
                    NamedPorts.add_route!(store, "knotcompute-inference", kc.apiPort, getpid())
                    println("NamedPort: http://knotcompute-inference.localhost:$(NamedPorts.DEFAULT_PROXY_PORT)")
                catch e
                    @warn "Could not register KnotCompute NamedPort route" error=e
                end
                
                started = start_provider(kc; config=Dict{Symbol,Any}(
                    :enable_relay => enable_relay,
                    :enable_mdns => enable_mdns,
                ))
                
                if started
                    try
                        FlootyAbstract.set_inference_api_url(kc, "http://knotcompute-inference.localhost:$(NamedPorts.DEFAULT_PROXY_PORT)/inference")
                        println("KnotCompute [Rust]: API URL set to NamedPorts proxy")
                    catch e
                        @warn "Could not set KnotCompute NamedPorts API URL" error=e
                    end
                    println("KnotCompute [Rust]: ENABLED ($(enable_bootstrap ? "bootstrap+peer" : "peer"))")
                else
                    println("KnotCompute [Rust]: FAILED")
                end
            catch e
                println("KnotCompute [Rust]: ERROR ($e)")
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
        
        # Stop KnotCompute (Rust) if running
        try
            kc = FlootyStreams.GLOBAL_KNOTCOMPUTE_PROVIDER[]
            if kc !== nothing && kc.nodeRunning
                stop_provider(kc)
                println("KnotCompute [Rust]: Stopped")
            end
        catch e
            @warn "Error stopping KnotCompute [Rust]" error=e
        end
        
        stop_server!(server)
        NamedPorts.remove_route!(store, name)
end
end

"""
    start_node_server!(config::NodeConfig=NodeConfig()) -> (NodeService, WebSocketServer)

Start the headless node and its protocol server. This is the entry point used
by clients that want FlootyCore in-process; the process-wide service is also
available through `GLOBAL_NODE_SERVICE`.
"""
function start_node_server!(config::NodeConfig=NodeConfig())
    service = start_node!(config)
    model = get_model()
    handler = CoreProtocolHandler()
    server = WebSocketServer(handler; host=config.host, port=config.port,
                             http_handler=node_http_handler(service))
    model.active_server = server
    start_server!(server)
    return service, server
end

function run_node_server(; kwargs...)
    service, server = start_node_server!(NodeConfig(; kwargs...))
    println("FlootyCore node listening on http://$(service.config.host):$(service.config.port)")
    println("Hub: $(node_status(service).hub_url)")
    try
        while server.running
            sleep(1)
        end
    catch e
        e isa InterruptException || rethrow()
        println("\nShutting down...")
    finally
        stop_node_server!(server)
        stop_node!(service)
    end
end

stop_node_server!(server::WebSocketServer) = stop_server!(server)

export start_node_server!, stop_node_server!, run_node_server

function _print_node_help()
    println("FlootyCore headless node")
    println()
    println("Usage: julia -m FlootyCore [options]")
    println()
    println("Options:")
    println("  --host HOST              Bind address (default: 127.0.0.1)")
    println("  --port PORT              HTTP/WebSocket port (default: 8081)")
    println("  --hub-host HOST          FlootyHub bind address (default: 127.0.0.1)")
    println("  --hub-port PORT          FlootyHub port (default: 4434)")
    println("  --hub-ctx N              Hub context size (default: 8192)")
    println("  --hub-gpu-layers N       Hub GPU layers (default: 99)")
    println("  --hub-threads N          Hub CPU threads (default: 4)")
    println("  --hub-idle-unload SEC    Unload idle Hub models after SEC seconds (0 = off)")
    println("  --hub-api-key KEY        Bearer token for FlootyHub")
    println("  --no-serve-models        Do not expose local GGUF models")
    println("  --bootstrap-peer ADDR    Bootstrap peer (repeatable)")
    println("  --bootstrap-addr ADDR    Comma-separated bootstrap peers")
    println("  --membership-secret S    Shared P2P membership secret")
    println("  --no-mdns                Disable mDNS local discovery")
    println("  --no-relay               Disable relay transport")
    println("  --share                  Publish the Hub through zrok")
    println("  --zrok-bin PATH          zrok executable (default: auto-detect zrok/zrok2)")
    println("  --zrok-auth USER:PASS    zrok basic auth for the share")
    println("  --zrok-name NAME         zrok2 name selection (NAME or NAMESPACE:NAME)")
    println("  --log-level LEVEL        debug, info, warn, error (default: warn)")
    println("  --legacy-p2p             Use the legacy P2P server CLI")
    println("  --help, -h               Show this help")
end

function _run_node_main(ARGS)
    host = "127.0.0.1"
    port = 8081
    hub_host = "127.0.0.1"
    hub_port = 4434
    hub_ctx = 8192
    hub_gpu_layers = 99
    hub_threads = 4
    hub_idle_unload = 0
    hub_api_key = ""
    serve_models = true
    bootstrap_peers = String[]
    membership_secret_value = ""
    enable_mdns = true
    enable_relay = true
    share = false
    zrok_bin = ""
    zrok_auth = ""
    zrok_name = ""
    log_level = "warn"

    i = 1
    while i <= length(ARGS)
        arg = ARGS[i]
        if arg == "--host" && i + 1 <= length(ARGS)
            host = ARGS[i+1]
            i += 2
        elseif arg == "--port" && i + 1 <= length(ARGS)
            port = parse(Int, ARGS[i+1])
            i += 2
        elseif arg == "--hub-host" && i + 1 <= length(ARGS)
            hub_host = ARGS[i+1]
            i += 2
        elseif arg == "--hub-port" && i + 1 <= length(ARGS)
            hub_port = parse(Int, ARGS[i+1])
            i += 2
        elseif arg == "--hub-ctx" && i + 1 <= length(ARGS)
            hub_ctx = parse(Int, ARGS[i+1])
            i += 2
        elseif arg == "--hub-gpu-layers" && i + 1 <= length(ARGS)
            hub_gpu_layers = parse(Int, ARGS[i+1])
            i += 2
        elseif arg == "--hub-threads" && i + 1 <= length(ARGS)
            hub_threads = parse(Int, ARGS[i+1])
            i += 2
        elseif arg == "--hub-idle-unload" && i + 1 <= length(ARGS)
            hub_idle_unload = parse(Int, ARGS[i+1])
            i += 2
        elseif arg == "--hub-api-key" && i + 1 <= length(ARGS)
            hub_api_key = ARGS[i+1]
            i += 2
        elseif arg == "--no-serve-models"
            serve_models = false
            i += 1
        elseif arg == "--serve-models"
            serve_models = true
            i += 1
        elseif arg == "--bootstrap-peer" && i + 1 <= length(ARGS)
            push!(bootstrap_peers, ARGS[i+1])
            i += 2
        elseif arg == "--bootstrap-addr" && i + 1 <= length(ARGS)
            append!(bootstrap_peers, split(ARGS[i+1], ','; keepempty=false))
            i += 2
        elseif arg == "--membership-secret" && i + 1 <= length(ARGS)
            membership_secret_value = ARGS[i+1]
            i += 2
        elseif arg == "--no-mdns"
            enable_mdns = false
            i += 1
        elseif arg == "--no-relay"
            enable_relay = false
            i += 1
        elseif arg == "--share"
            share = true
            i += 1
        elseif arg == "--zrok-bin" && i + 1 <= length(ARGS)
            zrok_bin = ARGS[i+1]
            i += 2
        elseif arg == "--zrok-auth" && i + 1 <= length(ARGS)
            zrok_auth = ARGS[i+1]
            i += 2
        elseif arg == "--zrok-name" && i + 1 <= length(ARGS)
            zrok_name = ARGS[i+1]
            i += 2
        elseif arg == "--log-level" && i + 1 <= length(ARGS)
            log_level = lowercase(ARGS[i+1])
            i += 2
        elseif arg == "--help" || arg == "-h"
            _print_node_help()
            return
        else
            @warn "Unknown node option; use --legacy-p2p for the old P2P CLI" option=arg
            i += 1
        end
    end

    level = get(
        Dict("debug" => Base.CoreLogging.Debug, "info" => Base.CoreLogging.Info,
             "warn" => Base.CoreLogging.Warn, "error" => Base.CoreLogging.Error),
        log_level,
        Base.CoreLogging.Warn
    )
    Base.CoreLogging.global_logger(Base.CoreLogging.ConsoleLogger(stderr, level))

    run_node_server(host=host, port=port,
                    hub_host=hub_host, hub_port=hub_port,
                    hub_ctx=hub_ctx, hub_gpu_layers=hub_gpu_layers,
                    hub_threads=hub_threads,
                    hub_idle_unload=hub_idle_unload,
                    hub_api_key=hub_api_key,
                    serve_models=serve_models,
                    bootstrap_peers=bootstrap_peers,
                    membership_secret=membership_secret_value,
                    enable_mdns=enable_mdns, enable_relay=enable_relay,
                    share=share, zrok_bin=zrok_bin, zrok_auth=zrok_auth,
                    zrok_name=zrok_name)
end

function (@main)(ARGS)
    if !("--legacy-p2p" in ARGS)
        _run_node_main(ARGS)
        return
    end
    filter!(x -> x != "--legacy-p2p", ARGS)

    if isempty(ARGS) || ARGS == [""]
        println("FlootyCore Server")
        println()
        println("Usage: julia -m FlootyCore [options]")
        println()
        println("Options:")
        println("  --host HOST              Bind address (default: 0.0.0.0)")
        println("  --port PORT              Port number (default: 8081)")
        println("  --log-level LEVEL        Logging level: debug, info, warn, error (default: warn)")
        println()
        println("P2P Provider Options:")
        println("  --bootstrap              Start P2P provider as bootstrap + peer (provider node)")
        println("  --peer                   Start P2P provider as peer only (discovers existing bootstrap)")
        println("  --no-p2p                 Skip starting any P2P provider (web UI only)")
        println("  --bootstrap-addr ADDR    Bootstrap multiaddress (for --peer mode)")
        println("  --p2p-provider NAME      P2P provider: peercompute, barelibp2p, knotcompute, both (default: peercompute)")
        println("  --barelibp2p             Shortcut for --p2p-provider barelibp2p")
        println("  --knotcompute            Shortcut for --p2p-provider knotcompute")
        println("  --use-both               Start all configured P2P providers simultaneously")
        println()
        println("  --help, -h               Show this help")
        return
    end
    
    host = "0.0.0.0"
    port = 8081
    log_level = "warn"
    bootstrap_enable = false
    peer_enable = false
    p2p_provider = "peercompute"
    use_both = false
    bootstrap_addr = ""
    enable_nat = true
    enable_relay = true
    enable_hole_punching = true
    enable_mdns = true
    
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
        elseif ARGS[i] == "--bootstrap-addr" && i + 1 <= length(ARGS)
            bootstrap_addr = ARGS[i+1]
            i += 2
        elseif ARGS[i] == "--p2p-provider" && i + 1 <= length(ARGS)
            p2p_provider = ARGS[i+1]
            i += 2
        elseif ARGS[i] == "--use-both"
            use_both = true
        elseif ARGS[i] == "--no-p2p"
            bootstrap_enable = false
            peer_enable = false
            i += 1
        elseif ARGS[i] == "--no-nat"
            enable_nat = false
            i += 1
        elseif ARGS[i] == "--no-relay"
            enable_relay = false
            i += 1
        elseif ARGS[i] == "--no-hole-punch"
            enable_hole_punching = false
            i += 1
        elseif ARGS[i] == "--no-mdns"
            enable_mdns = false
            i += 1
        elseif ARGS[i] == "--barelibp2p"
            p2p_provider = "barelibp2p"
            i += 1
        elseif ARGS[i] == "--knotcompute"
            p2p_provider = "knotcompute"
            i += 1
        elseif ARGS[i] == "--help" || ARGS[i] == "-h"
            println("FlootyCore Server")
            println()
            println("Usage: julia -m FlootyCore [options]")
            println()
            println("Options:")
            println("  --host HOST              Bind address (default: 0.0.0.0)")
            println("  --port PORT              Port number (default: 8081)")
            println("  --log-level LEVEL        Logging level: debug, info, warn, error (default: warn)")
            println()
            println("P2P Provider Options:")
            println("  --bootstrap              Start P2P provider as bootstrap + peer (provider node)")
            println("  --peer                   Start P2P provider as peer only (discovers existing bootstrap)")
            println("  --no-p2p                 Skip starting any P2P provider (web UI only)")
            println("  --bootstrap-addr ADDR    Bootstrap multiaddress (for --peer mode)")
            println("  --p2p-provider NAME      P2P provider: peercompute, barelibp2p, knotcompute, both (default: peercompute)")
            println("  --barelibp2p             Shortcut for --p2p-provider barelibp2p")
            println("  --knotcompute            Shortcut for --p2p-provider knotcompute")
            println("  --use-both               Start all configured P2P providers simultaneously")
            println()
            println("P2P Network Options:")
            println("  --no-nat                 Disable NAT traversal (AutoNAT)")
            println("  --no-relay               Disable circuit relay")
            println("  --no-hole-punch          Disable hole-punching (DCUtR)")
            println("  --no-mdns                Disable mDNS local discovery")
            println()
            println("  --help, -h               Show this help")
            return
        end
    end
    
    level = get(
        Dict("debug" => Base.CoreLogging.Debug, "info" => Base.CoreLogging.Info, "warn" => Base.CoreLogging.Warn, "error" => Base.CoreLogging.Error),
        log_level,
        Base.CoreLogging.Warn
    )
    Base.CoreLogging.global_logger(Base.CoreLogging.ConsoleLogger(stderr, level))
    
    # Set RUST_LOG so Rust tracing (via KnotCompute2.enableTracing) respects --log-level
    rust_log = if log_level == "debug"
        "knotcompute=debug,iroh=warn,quinn=warn,rustls=warn,h3=warn"
    elseif log_level == "info"
        "knotcompute=info,iroh=warn,quinn=warn,rustls=warn,h3=warn"
    else
        "knotcompute=warn,iroh=warn,quinn=warn,rustls=warn,h3=warn"
    end
    ENV["RUST_LOG"] = rust_log
    
    # Validate p2p_provider
    if !(p2p_provider in ["peercompute", "barelibp2p", "julia", "knotcompute", "both"])
        @warn "Unknown p2p-provider: $p2p_provider, using 'peercompute'"
        p2p_provider = "peercompute"
    end
    
    # Normalize 'julia' to 'barelibp2p'
    if p2p_provider == "julia"
        p2p_provider = "barelibp2p"
    end
    
    run_server(host=host, port=port, 
               enable_bootstrap=bootstrap_enable, enable_peer=peer_enable,
               p2p_provider=p2p_provider, use_both=use_both,
               bootstrap_addr=bootstrap_addr,
               enable_nat=enable_nat, enable_relay=enable_relay,
               enable_hole_punching=enable_hole_punching, enable_mdns=enable_mdns)
end

end # module FlootyCore
