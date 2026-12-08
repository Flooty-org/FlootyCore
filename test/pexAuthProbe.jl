# pexAuthProbe.jl — multi-node auth + transitive PEX integration probe.
#
# A serves models. B joins A. C joins A only and must discover B through PEX.
# D joins A with the wrong membership secret and must be rejected.
#
# Run: julia --startup-file=no --project=. test/pexAuthProbe.jl
using Sockets
using JSON

const CHILD = joinpath(@__DIR__, "pexChild.jl")
const ROOT = normpath(joinpath(@__DIR__, ".."))
const SECRET = repeat("1", 64)
const WRONG = repeat("2", 64)

failures = String[]
function check(name::String, ok::Bool, detail = "")
    shown = isempty(detail) ? "" : string(detail)
    println(ok ? "PASS  " : "FAIL  ", name, isempty(shown) ? "" : "  [" * shown * "]")
    ok || push!(failures, name)
end

function free_port()
    listener = Sockets.listen(Sockets.localhost, 0)
    port = Sockets.getsockname(listener)[2]
    close(listener)
    return port
end

dir = mktempdir()
procs = Dict{String,Base.Process}()
logs = Dict{String,IOStream}()

function launch(role::String, secret::String)
    log = open(joinpath(dir, role * ".log"), "w")
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$ROOT $CHILD $role $(free_port()) $(free_port()) $secret $dir`
    procs[role] = run(pipeline(cmd, stdout=log, stderr=log); wait=false)
    logs[role] = log
end

function wait_file(name::String; timeout::Float64=60.0)
    path = joinpath(dir, name)
    deadline = time() + timeout
    while time() < deadline
        isfile(path) && return true
        sleep(0.25)
    end
    return false
end

read_result(name) = JSON.parse(read(joinpath(dir, name), String); dicttype = Dict{String,Any})

try
    launch("a", SECRET)
    check("node A starts", wait_file("a_ready") && wait_file("a_ticket.json"))

    launch("b", SECRET)
    check("node B joins and sees A's models", wait_file("b_result.json"),
          joinpath(dir, "b_result.json"))
    b = isfile(joinpath(dir, "b_result.json")) ? read_result("b_result.json") : nothing
    b === nothing || check("B sees peer models", b["ok"] === true, b["models"])

    launch("c", SECRET)
    check("node C discovers B through PEX", wait_file("c_result.json"),
          joinpath(dir, "c_result.json"))
    c = isfile(joinpath(dir, "c_result.json")) ? read_result("c_result.json") : nothing
    c === nothing || check("C sees B", c["b_visible"] === true, c["peers"])
    c === nothing || check("C sees peer models", c["models_visible"] === true, c["models"])

    launch("d", WRONG)
    check("node D finishes its join attempt", wait_file("d_result.json"),
          joinpath(dir, "d_result.json"))
    d = isfile(joinpath(dir, "d_result.json")) ? read_result("d_result.json") : nothing
    d === nothing || check("wrong membership secret is rejected",
                           d["ok"] === false && isempty(d["peers"]), d)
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

for role in ("a", "b", "c", "d")
    path = joinpath(dir, role * ".log")
    isfile(path) || continue
    text = read(path, String)
    occursin("ERROR", text) && println("--- ", role, " log ---\n", text)
end

println()
if isempty(failures)
    println("PEX_AUTH_PROBE_OK")
else
    println("FAILED CHECKS: ", join(failures, ", "))
    exit(1)
end
