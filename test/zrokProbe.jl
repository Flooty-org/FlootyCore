# zrokProbe.jl — opt-in lifecycle probe for public zrok sharing.
#
# Creates a short-lived public share, checks the Hub through it, unshares it,
# and verifies the share/process is gone. This touches the public internet and
# requires an authenticated zrok account, so it only runs when explicitly
# enabled:
#
#   FLOOTY_TEST_ZROK=1 julia --startup-file=no --project=. test/zrokProbe.jl
#
# Override the binary with FLOOTY_ZROK_BIN if zrok/zrok2 is not on PATH.
using HTTP
using JSON
using Sockets

const ROOT = normpath(joinpath(@__DIR__, ".."))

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

function zrok_pids()
    out = try
        read(`pgrep -f "zrok2 share public"`, String)
    catch
        ""
    end
    return [parse(Int, line) for line in split(strip(out), '\n') if !isempty(line)]
end

function wait_http(url::String; timeout::Real=45.0)
    deadline = time() + timeout
    while time() < deadline
        try
            response = HTTP.get(url; readtimeout=10)
            response.status == 200 && return true
        catch
        end
        sleep(1)
    end
    return false
end

function main()
zrok = get(ENV, "FLOOTY_ZROK_BIN",
           something(Sys.which("zrok2"), Sys.which("zrok"), ""))
if get(ENV, "FLOOTY_TEST_ZROK", "") != "1" || isempty(zrok)
    println("ZROK_PROBE_SKIPPED (set FLOOTY_TEST_ZROK=1 and install/authenticate zrok)")
    exit(0)
end

port = free_port()
hub_port = free_port()
base = "http://127.0.0.1:$port"
log_path = joinpath(mktempdir(), "core.log")
log = open(log_path, "w")
cmd = `$(Base.julia_cmd()) --startup-file=no --project=$ROOT -m FlootyCore
       --port $port --hub-port $hub_port --no-serve-models --no-mdns
       --zrok-bin $zrok`
proc = run(pipeline(cmd, stdout=log, stderr=log); wait=false)
before = Set(zrok_pids())
url = ""
shared = false

try
    check("core starts", wait_http(base * "/health"; timeout=60))
    response = HTTP.post(base * "/control/share", ["Content-Type" => "application/json"],
                         "{}"; readtimeout=40)
    body = JSON.parse(response.body; dicttype = Dict{String,Any})
    url = String(get(body, :url, ""))
    shared = !isempty(url)
    check("creates a public share", response.status == 200 && startswith(url, "https://"), url)
    check("share is reachable", shared && wait_http(url * "/health"), url)
    check("share serves model tags", shared && HTTP.get(url * "/api/tags"; readtimeout=15).status == 200)

    status = JSON.parse(HTTP.get(base * "/control/status"; readtimeout=10).body)
    check("status reports the share", String(get(status, :share_url, "")) == url)

    unshare = HTTP.post(base * "/control/unshare", ["Content-Type" => "application/json"],
                        "{}"; readtimeout=20)
    shared = false
    check("unshares", unshare.status == 200 && JSON.parse(unshare.body)[:ok] === true)
    status = JSON.parse(HTTP.get(base * "/control/status"; readtimeout=10).body)
    check("status clears the share", isempty(String(get(status, :share_url, ""))))

    sleep(2)
    new_pids = setdiff(Set(zrok_pids()), before)
    check("zrok process exits", isempty(new_pids), collect(new_pids))
finally
    if shared
        try
            HTTP.post(base * "/control/unshare", ["Content-Type" => "application/json"],
                      "{}"; readtimeout=10)
        catch
        end
    end
    try kill(proc, Base.SIGINT) catch end
    for _ in 1:80
        process_exited(proc) && break
        sleep(0.25)
    end
    process_exited(proc) || kill(proc, Base.SIGKILL)
    for pid in setdiff(Set(zrok_pids()), before)
        try kill(pid, Base.SIGKILL) catch end
    end
    try close(log) catch end
end

if !isempty(failures)
    println("--- core log ---")
    println(read(log_path, String))
    println("FAILED CHECKS: ", join(failures, ", "))
    exit(1)
end
println("ZROK_PROBE_OK")
end

main()
