# p2pCoreProbe.jl — two-node live-inference probe.
#
# Node A serves lfm3. Node B joins A by ticket. The probe checks that B lists
# A's models and that B can run chat through the peer. This loads a real GGUF
# and uses iroh transport, so it only runs when explicitly enabled:
#
#   FLOOTY_TEST_P2P=1 julia --startup-file=no --project=. test/p2pCoreProbe.jl
#
# Requires lfm3-1.7b-gguf:q4_k_m to be installed in FlootyHub.
using HTTP
using JSON
using Sockets
using FlootyHub

const CHILD = joinpath(@__DIR__, "p2pChild.jl")
const ROOT = normpath(joinpath(@__DIR__, ".."))
const SECRET = repeat("3", 64)
const PROMPT_MODEL = "lfm3-1.7b-gguf:q4_k_m"
const MODEL_MATCH = "lfm3"

if get(ENV, "FLOOTY_TEST_P2P", "") != "1"
    println("P2P_PROBE_SKIP (set FLOOTY_TEST_P2P=1)")
    exit(0)
end

model_available = any(e -> e.name == PROMPT_MODEL && FlootyHub.model_available(e),
                      FlootyHub.installed_models())
if !model_available
    println("P2P_PROBE_SKIP (missing model: $PROMPT_MODEL)")
    exit(0)
end

function shown(detail)
    detail === nothing && return ""
    try
        return string(detail)
    catch
        return "<" * string(typeof(detail)) * ">"
    end
end

failures = String[]
function check(name::String, ok::Bool, detail = "")
    text = shown(detail)
    println(ok ? "PASS  " : "FAIL  ", name, isempty(text) ? "" : "  [" * text * "]")
    ok || push!(failures, name)
end

function free_port()
    listener = Sockets.listen(Sockets.localhost, 0)
    port = Sockets.getsockname(listener)[2]
    close(listener)
    return port
end

dir = mktempdir(tempdir(); prefix = "p2p_core_probe_", cleanup = false)
procs = Dict{String,Base.Process}()
logs = Dict{String,IOStream}()

function launch(role::String)
    log = open(joinpath(dir, role * ".log"), "w")
    port = free_port()
    hub_port = free_port()
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$ROOT $CHILD $role $port $hub_port $SECRET $dir`
    procs[role] = run(pipeline(cmd, stdout=log, stderr=log); wait=false)
    logs[role] = log
    return port
end

function wait_file(name::String; timeout::Float64=120.0)
    path = joinpath(dir, name)
    deadline = time() + timeout
    while time() < deadline
        isfile(path) && return true
        sleep(0.25)
    end
    return false
end

function read_result(name::String)
    path = joinpath(dir, name)
    isfile(path) || return nothing
    return JSON.parse(read(path, String); dicttype = Dict{String,Any})
end

let
try
    a_port = launch("a")
    check("node A starts", wait_file("a_ready") && wait_file("a_ticket.json"))

    b_port = launch("b")
    check("node B joins and discovers models", wait_file("b_result.json"))

    b = read_result("b_result.json")
    b_summary = b === nothing ? "missing" :
        "joined=" * string(b["joined"]) *
        " peers=" * string(length(b["peers"])) *
        " visible=" * string(b["models_visible"])
    check("B joins A", b !== nothing && b["joined"] === true, b_summary)
    check("B sees A's models", b !== nothing && b["models_visible"] === true, b_summary)

    status = nothing
    try
        status = JSON.parse(HTTP.get("http://127.0.0.1:$b_port/control/status";
                                     readtimeout=10).body)
        peers = get(status, :peers, Any[])
        check("B's status reports one peer with models",
              length(peers) >= 1 && any(p -> !isempty(get(p, :models, Any[])), peers),
              length(peers))
    catch e
        check("B's status reports one peer with models", false, e)
    end

    models = try
        JSON.parse(HTTP.get("http://127.0.0.1:$b_port/control/models";
                            readtimeout=10).body)["models"]
    catch e
        check("B lists peer models", false, e)
        models = Any[]
    end
    p2p = [String(m.name) for m in models if String(m.backend) == "remote"]
    matches = [m for m in p2p if occursin(MODEL_MATCH, m)]
    check("B lists A's lfm3 model", !isempty(matches), p2p)

    if !isempty(matches)
        model = matches[1]
        body = JSON.json(Dict(
            "model" => model,
            "stream" => false,
            "messages" => [Dict("role" => "user",
                                "content" => "Reply with exactly: p2p-core-ok")],
        ))
            response = try
            HTTP.post("http://127.0.0.1:$b_port/api/chat";
                      readtimeout=240,
                      headers=["Content-Type" => "application/json"],
                      body=body)
        catch e
            check("B chats through the peer", false, e)
            response = nothing
        end

        if response !== nothing
            content = try
                String(JSON.parse(response.body; dicttype = Dict{String,Any})[:message][:content])
            catch e
                e
            end
            check("B chats through the peer",
                  response.status == 200 && content isa AbstractString &&
                  occursin("p2p-core-ok", content),
                  content)
        end
    end
finally
    write(joinpath(dir, "stop"), "1")
    for (role, proc) in procs
        for _ in 1:120
            process_exited(proc) && break
            sleep(0.25)
        end
        process_exited(proc) || kill(proc, Base.SIGKILL)
    end
    for log in values(logs)
        try close(log) catch end
    end
end
end

if !isempty(failures)
    println("Probe files: ", dir)
    for role in ("a", "b")
        path = joinpath(dir, role * ".log")
        isfile(path) || continue
        println("--- ", role, " log ---")
        println(read(path, String))
    end
    println("FAILED CHECKS: ", join(failures, ", "))
    exit(1)
end
rm(dir; recursive = true, force = true)
println("P2P_CORE_PROBE_OK")
