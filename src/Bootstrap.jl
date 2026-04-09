"""
    Bootstrap.jl

Bootstrap node management for PeerCompute P2P network.
Runs a bootstrap node in FlootyCore to enable peer discovery.
"""
module Bootstrap

using PeerCompute
using Logging

export BootstrapConfig, BootstrapNode
export start_bootstrap, stop_bootstrap, get_bootstrap_info
export get_multiaddresses, is_running

"""
    BootstrapConfig

Configuration for bootstrap node.
"""
Base.@kwdef struct BootstrapConfig
    p2p_port::Int = 4001
    api_port::Int = 5001
    static_key_file::String = ""
    enable::Bool = false  # Disabled by default
end

"""
    BootstrapNode

Handle to running bootstrap node.
"""
mutable struct BootstrapNode
    config::BootstrapConfig
    running::Bool
    node_id::String
    multiaddresses::Vector{String}

    function BootstrapNode(config::BootstrapConfig)
        new(config, false, "", String[])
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

Start bootstrap node with given configuration.
"""
function start_bootstrap(config::BootstrapConfig)::Union{BootstrapNode, Nothing}
    config.enable || return nothing

    node = get_or_create(config)
    node.running && return node

    try
        @info "Starting PeerCompute bootstrap node..." port=config.p2p_port

        # Generate static key if path provided and doesn't exist
        if !isempty(config.static_key_file) && !isfile(config.static_key_file)
            mkpath(dirname(config.static_key_file))
            PeerCompute.generate_static_key(config.static_key_file)
            @info "Generated static key" path=config.static_key_file
        end

        # Start bootstrap node
        PeerCompute.start_bootstrap_node_with_config(
            config.p2p_port,
            config.api_port,
            config.static_key_file
        )

        # Get node info
        node.node_id = PeerCompute.get_bootstrap_node_id()
        node.multiaddresses = PeerCompute.get_bootstrap_multiaddresses()
        node.running = true

        @info "Bootstrap node started" node_id=node.node_id[1:min(16, length(node.node_id))]
        @info "Bootstrap addresses:" node.multiaddresses

        return node
    catch e
        @error "Failed to start bootstrap node" error=e
        return nothing
    end
end

"""
    stop_bootstrap() -> Bool

Stop the running bootstrap node.
"""
function stop_bootstrap()::Bool
    BOOTSTRAP_NODE[] === nothing && return true

    try
        @info "Stopping bootstrap node..."
        PeerCompute.stop_bootstrap_node()
        BOOTSTRAP_NODE[].running = false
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
        "p2p_port" => node.config.p2p_port,
        "api_port" => node.config.api_port,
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
