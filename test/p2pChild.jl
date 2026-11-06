# p2pChild.jl — one node in the two-node live-inference probe.
# Invoked by p2pCoreProbe.jl; not intended to be run directly.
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
    hub_ctx = 2048,
    hub_gpu_layers = 0,
    hub_threads = 2,
    enable_mdns = false,
    membership_secret = secret,
)

svc, srv = start_node_server!(cfg)
try
    write(joinpath(dir, role * "_ready"), "1")

    if role == "a"
        tickets = JSON3.read(FlootyStreams.FlootyCompute.getMultiaddresses(),
                             Vector{String})
        write(joinpath(dir, "a_ticket.json"), JSON3.write(tickets))
    end

    if role == "b"
        ticket = JSON3.read(read(joinpath(dir, "a_ticket.json"), String),
                            Vector{String})[1]
        joined = join_network!(svc, ticket)

        deadline = time() + 60
        peers = NamedTuple[]
        while time() < deadline
            peers = FlootyStreams.discover_peers(svc.compute)
            any(p -> !isempty(p.models), peers) && break
            sleep(0.25)
        end

        result = Dict(
            "joined" => joined,
            "peers" => [p.peer_id for p in peers],
            "peer_models" => [p.models for p in peers],
            "models" => [m.name for m in node_models(svc)],
            "models_visible" => any(p -> !isempty(p.models), peers),
            "ok" => joined,
        )
        write(joinpath(dir, "b_result.json"), JSON3.write(result))
        write(joinpath(dir, "b_ready"), "1")
    end

    while !isfile(joinpath(dir, "stop"))
        sleep(0.2)
    end
finally
    try stop_server!(srv) catch end
    try stop_node!(svc) catch end
end
