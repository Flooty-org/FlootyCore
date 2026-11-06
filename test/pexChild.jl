# pexChild.jl — one node in the multi-node PEX/auth probe.
# Invoked by pexAuthProbe.jl; not intended to be run directly.
using FlootyCore
using FlootyWebSockets
using FlootyStreams
using JSON3

role = ARGS[1]
port = parse(Int, ARGS[2])
hub_port = parse(Int, ARGS[3])
secret = ARGS[4]
dir = ARGS[5]

cfg = NodeConfig(
    host = "127.0.0.1",
    port = port,
    hub_host = "127.0.0.1",
    hub_port = hub_port,
    serve_models = role == "a",
    hub_ctx = 1024,
    hub_gpu_layers = 0,
    hub_threads = 2,
    enable_mdns = false,
    membership_secret = secret,
)

svc, srv = start_node_server!(cfg)
try
    write(joinpath(dir, role * "_ready"), "1")
    if role in ("a", "b")
        tickets = JSON3.read(FlootyStreams.FlootyCompute.getMultiaddresses(),
                             Vector{String})
        write(joinpath(dir, role * "_ticket.json"), JSON3.write(tickets))
    end
    role == "b" && write(joinpath(dir, "b_id"), svc.compute.nodeId)

    if role in ("b", "c", "d")
        ticket = JSON3.read(read(joinpath(dir, "a_ticket.json"), String),
                            Vector{String})[1]
        joined = join_network!(svc, ticket)

        deadline = time() + 20
        peers = NamedTuple[]
        while time() < deadline
            peers = FlootyStreams.discover_peers(svc.compute)
            if role == "b"
                any(p -> !isempty(p.models), peers) && break
            elseif role == "c"
                b_id = strip(read(joinpath(dir, "b_id"), String))
                any(p -> p.peer_id == b_id, peers) && any(p -> !isempty(p.models), peers) && break
            else
                isempty(peers) && time() > deadline - 15 && break
            end
            sleep(0.25)
        end

        b_id = isfile(joinpath(dir, "b_id")) ? strip(read(joinpath(dir, "b_id"), String)) : ""
        result = Dict(
            "joined" => joined,
            "peers" => [p.peer_id for p in peers],
            "models" => [m.name for m in node_models(svc)],
            "b_visible" => !isempty(b_id) && any(p -> p.peer_id == b_id, peers),
            "models_visible" => any(p -> !isempty(p.models), peers),
            "ok" => any(p -> !isempty(p.models), peers),
        )
        write(joinpath(dir, role * "_result.json"), JSON3.write(result))
    end

    if role in ("a", "b")
        while !isfile(joinpath(dir, "stop"))
            sleep(0.2)
        end
    end
finally
    try stop_server!(srv) catch end
    try stop_node!(svc) catch end
end
