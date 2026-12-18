"""
    node.jl

Headless Flooty node service: owns the local model runtime (FlootyHub), the
P2P transport (FlootyCompute), the provider router, and the optional public
share. Clients talk to this service; they never start providers themselves.
"""

using Sockets

Base.@kwdef mutable struct NodeConfig
    host::String = "127.0.0.1"
    port::Int = 8081
    hub_host::String = "127.0.0.1"
    hub_port::Int = 4434
    hub_ctx::Int = 0
    hub_gpu_layers::Int = 99
    hub_threads::Int = 4
    hub_idle_unload::Int = 0
    hub_api_key::String = ""
    p2p_port::Int = 0
    p2p_api_port::Int = 0
    discovery_topic::String = "flootycompute-nodes-v1"
    bootstrap_peers::Vector{String} = String[]
    membership_secret::String = ""
    enable_mdns::Bool = true
    enable_relay::Bool = true
    serve_models::Bool = true
    compute::Bool = true
    share::Bool = false
    zrok_bin::String = ""
    zrok_auth::String = ""
    zrok_name::String = ""
end

mutable struct NodeService
    config::NodeConfig
    hub_task::Union{Task,Nothing}
    hub_process::Union{Base.Process,Nothing}
    hub_log::Union{IO,Nothing}
    hub_owned::Bool
    local_provider::Union{FlootyAbstract.AbstractLLMProvider,Nothing}
    compute::Union{FlootyStreams.FlootyComputeProvider,Nothing}
    router::Union{FlootyStreams.RouterProvider,Nothing}
    share_process::Union{Base.Process,Nothing}
    share_url::String
    share_token::String
    ticket::String
    running::Bool
    lock::ReentrantLock

    function NodeService(config::NodeConfig)
        new(config, nothing, nothing, nothing, false, nothing, nothing, nothing,
            nothing, "", "", "", false, ReentrantLock())
    end
end

const GLOBAL_NODE_SERVICE = Ref{Union{NodeService,Nothing}}(nothing)
const PEER_SNAPSHOT = IdDict{Any,Vector{NamedTuple}}()
const PEER_SNAPSHOT_AT = IdDict{Any,Float64}()
const PEER_TASK = IdDict{Any,Task}()
const MODEL_SNAPSHOT = IdDict{Any,Vector{Any}}()
const MODEL_SNAPSHOT_AT = IdDict{Any,Float64}()
const MODEL_TASK = IdDict{Any,Task}()
const _SNAPSHOT_TTL_S = 30.0

function _cached_peers(service::NodeService)
    compute = service.compute
    compute === nothing && return NamedTuple[]
    task = get(PEER_TASK, service, nothing)
    if task !== nothing && istaskdone(task)
        try
            PEER_SNAPSHOT[service] = fetch(task)
            PEER_SNAPSHOT_AT[service] = time()
        catch
        end
        Base.delete!(PEER_TASK, service)
        task = nothing
    end
    if task === nothing
        # TTL-gated respawn: without this, every status call after a
        # completed refresh launches a fresh discovery (blocking FFI on
        # whichever thread the scheduler picks — measured on main).
        stale = !haskey(PEER_SNAPSHOT, service) ||
                (time() - get(PEER_SNAPSHOT_AT, service, 0.0) > _SNAPSHOT_TTL_S)
        if stale
            PEER_TASK[service] = Threads.@spawn try
                while Threads.threadid() == 1
                    sleep(0.001)
                end
                FlootyStreams.discover_peers(compute)
            catch
                NamedTuple[]
            end
        end
    end
    return get(PEER_SNAPSHOT, service, NamedTuple[])
end

function _cached_node_models(service::NodeService)
    task = get(MODEL_TASK, service, nothing)
    if task !== nothing && istaskdone(task)
        try
            MODEL_SNAPSHOT[service] = fetch(task)
            MODEL_SNAPSHOT_AT[service] = time()
        catch
        end
        Base.delete!(MODEL_TASK, service)
        task = nothing
    end
    if task === nothing
        stale = !haskey(MODEL_SNAPSHOT, service) ||
                (time() - get(MODEL_SNAPSHOT_AT, service, 0.0) > _SNAPSHOT_TTL_S)
        if stale
            MODEL_TASK[service] = Threads.@spawn try
                while Threads.threadid() == 1
                    sleep(0.001)
                end
                node_models(service)
            catch
                Any[]
            end
        end
    end
    return get(MODEL_SNAPSHOT, service, Any[])
end

function _terminate_process(process; timeout::Real = 2.0)
    for signal in (Base.SIGINT, Base.SIGTERM, Base.SIGKILL)
        process_running(process) || return true
        try
            kill(process, signal)
        catch
            process_running(process) || return true
            return false
        end
        deadline = time() + timeout
        while process_running(process) && time() < deadline
            sleep(0.1)
        end
    end
    return !process_running(process)
end

function _hub_health_url(config::NodeConfig)
    return "http://$(config.hub_host):$(config.hub_port)/health"
end

function _hub_openai_base(config::NodeConfig)
    return "http://$(config.hub_host):$(config.hub_port)/v1"
end

function _hub_headers(config::NodeConfig)
    isempty(strip(config.hub_api_key)) && return Pair{String,String}[]
    return ["Authorization" => "Bearer $(strip(config.hub_api_key))"]
end

function _hub_ready(config::NodeConfig; timeout::Real=3.0)
    try
        response = HTTP.get(_hub_health_url(config);
                            headers=_hub_headers(config),
                            readtimeout=Int(round(timeout)), retry=false)
        return response.status == 200
    catch
        return false
    end
end

function _wait_for_hub(config::NodeConfig; timeout::Real=90.0)
    deadline = time() + timeout
    while time() < deadline
        _hub_ready(config) && return true
        sleep(0.25)
    end
    return false
end

"""
    ensure_hub!(service) -> Bool

Start FlootyHub in-process unless a healthy Hub already answers on the
configured port. The Hub remains the only component that loads GGUF models.
"""
function _flootyhub_binary()
    path = Sys.which("flootyhub")
    path !== nothing && return path
    fallback = joinpath(homedir(), ".julia", "bin", "flootyhub")
    isfile(fallback) || error("flootyhub executable not found")
    return fallback
end

function _hub_command(binary::AbstractString, config::NodeConfig)
    cmd = `$(binary) serve --host $(config.hub_host) --port $(config.hub_port)
           --ctx $(config.hub_ctx) --gpu $(config.hub_gpu_layers)
           --threads $(config.hub_threads) --idle-unload $(config.hub_idle_unload)
           --parent-pid $(getpid()) --no-named-port`
    hub_key = strip(config.hub_api_key)
    isempty(hub_key) || (cmd = `$(cmd) --api-key $(hub_key)`)
    return cmd
end

function ensure_hub!(service::NodeService)
    config = service.config
    if _hub_ready(config)
        service.hub_owned = false
        return true
    end
    # Run the Hub as a child process. Running it in-process makes Core's
    # blocking HTTP calls to the Hub starve the Hub's own server task on a
    # single-threaded Julia runtime.
    binary = _flootyhub_binary()
    log_path = joinpath(tempdir(), "flootycore-hub-$(config.hub_port).log")
    log = open(log_path, "w")
    cmd = _hub_command(binary, config)
    # The flootyhub shim may pin a Julia path from an older Juliaup install.
    # Point it at this process's Julia so a Julia upgrade does not break the Hub.
    # setenv(cmd, pair...) replaces the child environment; forward the knobs
    # that control model hosting so slot/deadline settings reach the Hub.
    env = Pair{String,String}[
        "JULIA_APPS_JULIA_CMD" => joinpath(Sys.BINDIR, "julia"),
    ]
    for key in ("FLOOTY_SLOT_MODE", "FLOOTY_SLOT_SEQUENCES",
                "FLOOTY_MAX_GENERATION_SECONDS",
                "FLOOTY_MAX_PREFILL_SECONDS", "FLOOTY_DUMP_PROMPT",
                "FLOOTYHUB_HOME", "FLOOTYHUB_PORT", "FLOOTYHUB_HOST")
        value = get(ENV, key, "")
        isempty(value) || push!(env, key => value)
    end
    cmd = setenv(cmd, env)
    service.hub_process = run(pipeline(cmd, stdout=log, stderr=log); wait=false)
    service.hub_log = log
    service.hub_owned = true
    ok = _wait_for_hub(config)
    ok || @warn "[FlootyCore] Hub did not start" url=_hub_health_url(config)
    return ok
end

function _local_model_names(config::NodeConfig)
    config.serve_models || return String[]
    try
        entries = FlootyHub.installed_models()
        return String[e.name for e in entries if FlootyHub.model_available(e)]
    catch e
        @warn "[FlootyCore] could not list Hub models" exception=e
        return String[]
    end
end

"""
    membership_secret(config) -> String

Resolve the shared P2P membership secret. Explicit config wins, then
`FLOOTY_MEMBERSHIP_SECRET`, then `~/.flooty/membership.key` (generated on
first use). Nodes with the same secret and discovery topic form one network.
"""
function membership_secret(config::NodeConfig)
    configured = strip(config.membership_secret)
    isempty(configured) || return String(configured)
    from_env = strip(get(ENV, "FLOOTY_MEMBERSHIP_SECRET", ""))
    isempty(from_env) || return String(from_env)

    path = joinpath(homedir(), ".flooty", "membership.key")
    try
        isfile(path) && return String(strip(read(path, String)))
        mkpath(dirname(path))
        secret = replace(string(uuid4(), uuid4()), "-" => "")
        write(path, secret)
        chmod(path, 0o600)
        @info "[FlootyCore] generated membership secret" path=path
        return String(secret)
    catch e
        @warn "[FlootyCore] could not persist membership secret" exception=e
        return replace(string(uuid4(), uuid4()), "-" => "")
    end
end

"""
    ensure_compute!(service) -> Bool

Start the P2P transport and point it at the local Hub's OpenAI endpoint. The
transport advertises only models the Hub can actually serve.
"""
function _ensure_local_only!(service::NodeService)
    config = service.config
    hub_key = String(strip(config.hub_api_key))
    service.local_provider = config.serve_models ?
        FlootyStreams.OpenAIProvider(
            baseURL=_hub_openai_base(config),
            apiKey=hub_key) :
        nothing
    service.compute = nothing
    service.router = FlootyStreams.RouterProvider(
        local_provider=service.local_provider,
        remote_provider=nothing,
    )
    return true
end

function ensure_compute!(service::NodeService)
    config = service.config
    hub_key = String(strip(config.hub_api_key))
    service.local_provider = config.serve_models ?
        FlootyStreams.OpenAIProvider(
            baseURL=_hub_openai_base(config),
            apiKey=hub_key) :
        nothing
    models = _local_model_names(config)
    compute = FlootyStreams.FlootyComputeProvider(
        p2pPort=config.p2p_port,
        apiPort=config.p2p_api_port,
        discoveryTopic=config.discovery_topic,
        bootstrap_peers=config.bootstrap_peers,
        membership_secret=membership_secret(config),
        enableMdns=config.enable_mdns,
        enableRelay=config.enable_relay,
        local_api_url=config.serve_models ?
                      _hub_openai_base(config) * "/chat/completions" : nothing,
        model_names=models,
        wrapped=config.serve_models ? service.local_provider : nothing,
    )
    started = try
        FlootyStreams.start_provider(compute)
    catch e
        @warn "[FlootyCore] Compute start failed" exception=(e, catch_backtrace())
        false
    end
    if !started
        @warn "[FlootyCore] P2P transport unavailable; continuing local-only"
    end
    service.compute = compute
    started && try
        entries = FlootyHub.installed_models()
        ann = [Dict("name" => String(e.name),
                    "roles" => String[String(r) for r in e.roles])
               for e in entries if FlootyHub.model_available(e)]
        ok = FlootyStreams.announce_models!(compute, ann)
        @info "[FlootyCore] announced model roles" count = length(ann) ok = ok entries = ann
    catch err
        @warn "[FlootyCore] announce model roles failed" exception = err
    end
    service.ticket = _read_node_ticket(compute)
    service.router = FlootyStreams.RouterProvider(
        local_provider=service.local_provider,
        remote_provider=compute,
    )
    return started
end

"""
    start_node!(config::NodeConfig=NodeConfig()) -> NodeService

Start the headless node: Hub, Compute transport, and the local/remote router.
The caller is responsible for starting the protocol server with
`node_http_handler(service)` as its HTTP handler.
"""
function start_node!(config::NodeConfig=NodeConfig())
    service = NodeService(config)
    lock(service.lock) do
        service.running = true
        ensure_hub!(service)
        if config.compute
            ensure_compute!(service)
        else
            _ensure_local_only!(service)
        end
        if config.share
            try
                start_share!(service; auth=config.zrok_auth, name=config.zrok_name)
            catch e
                @warn "[FlootyCore] share failed" exception=e
            end
        end
    end
    GLOBAL_NODE_SERVICE[] = service
    return service
end

function stop_node!(service::NodeService)
    lock(service.lock) do
        service.running = false
        try
            stop_share!(service)
        catch e
            @debug "[FlootyCore] share stop failed" exception=e
        end
        if service.compute !== nothing
            try
                FlootyStreams.stop_provider(service.compute)
            catch e
                @debug "[FlootyCore] compute stop failed" exception=e
            end
        end
        if service.hub_owned && service.hub_process !== nothing
            try
                _terminate_process(service.hub_process)
            catch e
                @debug "[FlootyCore] hub stop failed" exception=e
            end
            service.hub_process = nothing
            service.hub_owned = false
        end
        if service.hub_log !== nothing
            try
                close(service.hub_log)
            catch
            end
            service.hub_log = nothing
        end
    end
    GLOBAL_NODE_SERVICE[] === service && (GLOBAL_NODE_SERVICE[] = nothing)
    return true
end

function node_models(service::NodeService)
    service.router === nothing && return FlootyStreams.RouterModel[]
    models = FlootyAbstract.list_provider_models(service.router)
    self_id = service.compute === nothing ? "" : service.compute.nodeId
    isempty(self_id) && return models
    # Discovery also sees this node; do not advertise our own models as peers.
    return [m for m in models
            if !(m.backend == :remote && m.peer_id == self_id)]
end

function _model_roles(m::FlootyStreams.RouterModel)
    if m.backend == :local
        entry = try
            FlootyHub.model_entry(m.model)
        catch
            nothing
        end
        entry === nothing && return String[]
        return String[String(r) for r in entry.roles]
    end
    # Remote/p2p: roles advertised by the peer for this model.
    pid = m.peer_id === nothing ? "" : String(m.peer_id)
    isempty(pid) && return String[]
    return try
        get(FlootyStreams.peer_model_roles(pid), String(m.model), String[])
    catch
        String[]
    end
end

function _model_status(m::FlootyStreams.RouterModel)
    return (
        name = m.name,
        model = m.model,
        backend = String(m.backend),
        peer_id = m.peer_id,
        provider = m.original_provider,
        roles = _model_roles(m),
    )
end

function node_status(service::NodeService)
    peers = _cached_peers(service)
    return (
        running = service.running,
        hub_url = _hub_openai_base(service.config),
        node_id = service.compute === nothing ? "" : service.compute.nodeId,
        peers = peers,
        models = [_model_status(m) for m in _cached_node_models(service)],
        share_url = service.share_url,
        share_token = service.share_token,
    )
end

function _read_node_ticket(compute)
    compute === nothing && return ""
    maddrs = try
        String(FlootyStreams.FlootyCompute.getMultiaddresses())
    catch
        return ""
    end
    tickets = try
        JSON.parse(maddrs; dicttype = Vector{String})
    catch
        String[]
    end
    return isempty(tickets) ? "" : String(first(tickets))
end

function node_ticket(service::NodeService)
    !isempty(service.ticket) && return service.ticket
    service.ticket = _read_node_ticket(service.compute)
    return service.ticket
end

function join_network!(service::NodeService, ticket::AbstractString)
    service.compute === nothing && error("P2P transport is not running")
    return FlootyStreams.add_peer(service.compute, String(ticket))
end

# ─── Public sharing (zrok) ─────────────────────────────────────────────

function _zrok_path(config::NodeConfig)
    configured = strip(config.zrok_bin)
    candidates = if !isempty(configured)
        [String(configured)]
    elseif isempty(strip(config.zrok_name))
        ["zrok", "zrok2"]
    else
        ["zrok2", "zrok"]
    end
    for candidate in candidates
        path = Sys.which(candidate)
        path !== nothing && return path
    end
    error("zrok executable not found (tried $(join(candidates, ", ")))")
end

function _zrok_name_selection(name::AbstractString)
    value = strip(name)
    isempty(value) && return ""
    return occursin(':', value) ? String(value) : "public:" * value
end

function _zrok_share_url(line::AbstractString)
    direct = match(r"https?://\S+", line)
    if direct !== nothing
        return String(rstrip(direct.match, ['.', ',', ')', ']', '"', '\'']))
    end
    msg = String(line)
    try
        obj = JSON.parse(line; dicttype = Dict{String,Any})
        if obj isa AbstractDict
            msg = String(get(obj, "msg", msg))
        end
    catch
    end
    endpoint = match(r"endpoints?:\s*(\S+)", msg)
    endpoint === nothing && return ""
    url = String(rstrip(endpoint.captures[1], ['.', ',', ')', ']', '"', '\'']))
    return startswith(url, r"https?://") ? url : "https://" * url
end

function _zrok_command(config::NodeConfig; auth::AbstractString="",
                       name::AbstractString=config.zrok_name)
    zrok = _zrok_path(config)
    selection = _zrok_name_selection(name)
    if !isempty(selection) && !occursin("zrok2", basename(zrok))
        error("zrok name selections require zrok2")
    end
    target = "http://$(config.hub_host):$(config.hub_port)"
    cmd = `$(zrok) share public --headless $(target)`
    isempty(selection) || (cmd = `$(cmd) -n $(selection)`)
    if !isempty(strip(auth))
        cmd = `$(cmd) --basic-auth $(String(auth))`
    end
    return cmd
end

"""
    _supervise_child(cmd, parent_pid) -> Cmd

Run a child under a tiny shell watchdog. If Core is SIGKILLed, the watchdog
sees its parent disappear and forwards SIGINT to the child (zrok ignores
SIGTERM but handles SIGINT). On a normal stop the watchdog forwards the signal
it receives. No-op on non-Unix platforms.
"""
function _supervise_child(cmd::Cmd, parent_pid::Integer)
    Sys.isunix() || return cmd
    script = raw"""
parent="$1"; shift
"$@" & child=$!
cleanup() {
  trap '' INT TERM
  kill -INT "$child" 2>/dev/null
  n=0
  while kill -0 "$child" 2>/dev/null && [ "$n" -lt 6 ]; do
    sleep 0.3
    n=$((n+1))
  done
  kill -KILL "$child" 2>/dev/null
  wait "$child" 2>/dev/null
  exit 0
}
trap cleanup INT TERM
while kill -0 "$parent" 2>/dev/null; do
  kill -0 "$child" 2>/dev/null || break
  sleep 2
done
cleanup
"""
    return Cmd(vcat(["sh", "-c", script, "sh", string(parent_pid)], cmd.exec))
end

"""
    start_share!(service; auth="", name=service.config.zrok_name) -> String

Expose the Hub through a public zrok share. zrok is ingress; the Hub's API key
(or zrok basic auth) remains the access gate. `name` selects a zrok2 name,
either `name` (public namespace) or `namespace:name`; reserved names keep the
URL stable across restarts.
"""
function start_share!(service::NodeService; auth::AbstractString="",
                      name::AbstractString=service.config.zrok_name)
    service.share_process !== nothing && return service.share_url
    cmd = _supervise_child(_zrok_command(service.config; auth=auth, name=name), getpid())
    out = Pipe()
    err = Pipe()
    process = run(pipeline(cmd, stdout=out, stderr=err); wait=false)
    service.share_process = process
    service.share_token = String(auth)

    reader = @async begin
        for line in eachline(out)
            url = _zrok_share_url(line)
            if !isempty(url)
                service.share_url = url
                @info "[FlootyCore] share ready" url=service.share_url
            end
        end
    end
    err_reader = @async begin
        for line in eachline(err)
            url = _zrok_share_url(line)
            if !isempty(url)
                service.share_url = url
                @info "[FlootyCore] share ready" url=service.share_url
            end
        end
    end

    deadline = time() + 20.0
    while isempty(service.share_url) && time() < deadline && process_running(process)
        sleep(0.2)
    end
    if isempty(service.share_url)
        @warn "[FlootyCore] zrok did not report a public URL"
        _terminate_process(process)
        service.share_process = nothing
        service.share_token = ""
    end
    return service.share_url
end

function stop_share!(service::NodeService)
    process = service.share_process
    service.share_process = nothing
    service.share_url = ""
    service.share_token = ""
    process === nothing && return false
    try
        _terminate_process(process; timeout=5.0)
    catch e
        @debug "[FlootyCore] could not stop zrok" exception=e
    end
    return true
end
