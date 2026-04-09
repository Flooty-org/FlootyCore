"""
    Bootstrap.jl

Bootstrap node management for PeerCompute P2P network.
Runs a bootstrap node in FlootyCore to enable peer discovery.
"""
module Bootstrap

using PeerCompute
using NamedPorts
using Logging

export BootstrapConfig, BootstrapNode
export start_bootstrap, stop_bootstrap, get_bootstrap_info
export get_multiaddresses, is_running

"""
    BootstrapConfig

Configuration for bootstrap node using NamedPorts for dynamic port allocation.
"""
Base.@kwdef struct BootstrapConfig
    p2p_named_port::String = "flooty-bootstrap-p2p"   # Named port for P2P (libp2p)
    api_named_port::String = "flooty-bootstrap-api"     # Named port for HTTP API
    static_key_file::String = ""
    enable::Bool = false
end

"""
    BootstrapNode

Handle to running bootstrap node with NamedPort resolution.
"""
mutable struct BootstrapNode
    config::BootstrapConfig
    running::Bool
    node_id::String
    multiaddresses::Vector{String}
    p2p_port::Int
    api_port::Int

    function BootstrapNode(config::BootstrapConfig)
        new(config, false, "", String[], 0, 0)
    end
end

# Global bootstrap node instance
const BOOTSTRAP_NODE = Ref{Union{BootstrapNode, Nothing}}(nothing)

"""
    get_or_create(config::BootstrapConfig) -> BootstrapNode

Get existing bootstrap node or create new one.
"""
function get_or_create(config::BootstrapConfig)::BootstrapNode
    if BOOTSTRAP_NODE[] === nothing
        BOOTSTRAP_NODE[] = BootstrapNode(config)
    end
    return BOOTSTRAP_NODE[]
end

"""
    start_bootstrap(config::BootstrapConfig) -> BootstrapNode

Start bootstrap node with NamedPort allocation.
"""
function start_bootstrap(config::BootstrapConfig)::Union{BootstrapNode, Nothing}
    config.enable || return nothing

    node = get_or_create(config)
    node.running && return node

    try
        # Allocate ports using NamedPorts (find free ports in 4000-4999 range)
        state_dir = NamedPorts.resolve_state_dir(NamedPorts.DEFAULT_PROXY_PORT)
        if !ispath(state_dir)
            mkpath(state_dir)
        end
        store = NamedPorts.RouteStore(state_dir)
        
        # Find or allocate ports
        p2p_port = try
            NamedPorts.find_port_by_name(config.p2p_named_port, default_port=4001)
        catch
            # Port not registered, find free one
            NamedPorts.find_free_port(4000, 4999)
        end
        
        api_port = try
            NamedPorts.find_port_by_name(config.api_named_port, default_port=5001)
        catch
            NamedPorts.find_free_port(5000, 5999)
        end
        
        # Register with NamedPorts
        NamedPorts.add_route!(store, config.p2p_named_port, p2p_port, getpid())
        NamedPorts.add_route!(store, config.api_named_port, api_port, getpid())
        
        node.p2p_port = p2p_port
        node.api_port = api_port

        @info "Starting PeerCompute bootstrap node..." p2p_port api_port

        # Generate static key if path provided and doesn't exist
        if !isempty(config.static_key_file) && !isfile(config.static_key_file)
            mkpath(dirname(config.static_key_file))
            PeerCompute.generate_static_key(config.static_key_file)
            @info "Generated static key" path=config.static_key_file
        end

        # Start bootstrap node
        PeerCompute.start_bootstrap_node(
            p2p_port,
            api_port,
            isnothing(config.static_key_file) ? "" : config.static_key_file
        )

        # Get node info
        node.node_id = PeerCompute.get_bootstrap_node_id()
        node.multiaddresses = PeerCompute.get_bootstrap_multiaddresses()
        node.running = true

        @info "Bootstrap node started" 
            node_id=node.node_id[1:min(16, length(node.node_id))]
            p2p_port=p2p_port
            api_port=api_port
            p2p_url="$(config.p2p_named_port).localhost:$(p2p_port)"
            api_url="$(config.api_named_port).localhost:$(api_port)"

        return node
    catch e
        @error "Failed to start bootstrap node" error=e
        return nothing
    end
end

"""
    stop_bootstrap() -> Bool

Stop the running bootstrap node and clean up NamedPorts.
"""
function stop_bootstrap()::Bool
    node = BOOTSTRAP_NODE[]
    (node === nothing || !node.running) && return true

    try
        @info "Stopping bootstrap node..."
        PeerCompute.stop_bootstrap_node()
        
        # Clean up NamedPorts
        try
            state_dir = NamedPorts.resolve_state_dir(NamedPorts.DEFAULT_PROXY_PORT)
            store = NamedPorts.RouteStore(state_dir)
            NamedPorts.remove_route!(store, node.config.p2p_named_port)
            NamedPorts.remove_route!(store, node.config.api_named_port)
        catch
            # Ignore cleanup errors
        end
        
        node.running = false
        @info "Bootstrap node stopped"
        return true
    catch e
        @error "Failed to stop bootstrap node" error=e
        return false
    end
end

"""
    get_bootstrap_info() -> Dict

Get bootstrap node information for sharing with peers.
"""
function get_bootstrap_info()::Dict{String, Any}
    node = BOOTSTRAP_NODE[]
    if node === nothing || !node.running
        return Dict(
            "running" => false,
            "multiaddresses" => String[]
        )
    end

    return Dict(
        "running" => true,
        "node_id" => node.node_id,
        "p2p_port" => node.p2p_port,
        "api_port" => node.api_port,
        "p2p_named_port" => node.config.p2p_named_port,
        "api_named_port" => node.config.api_named_port,
        "multiaddresses" => node.multiaddresses
    )
end

"""
    get_multiaddresses() -> Vector{String}

Get bootstrap node multiaddresses for peer configuration.
"""
function get_multiaddresses()::Vector{String}
    node = BOOTSTRAP_NODE[]
    (node === nothing || !node.running) && return String[]
    return node.multiaddresses
end

"""
    is_running() -> Bool

Check if bootstrap node is running.
"""
function is_running()::Bool
    node = BOOTSTRAP_NODE[]
    return node !== nothing && node.running
end

"""
    get_bootstrap_peer_string() -> String

Get bootstrap peer string for connecting other nodes.
Returns empty string if not running.
"""
function get_bootstrap_peer_string()::String
    addrs = get_multiaddresses()
    isempty(addrs) && return ""
    return join(addrs, ",")
end

end # module
