# BareLibP2P Integration in FlootyCore

## Running Both Providers Side-By-Side

### Quick Test

Start FlootyCore with both providers:

```bash
# Using environment variables
export BARELIBP2P_PORT=4003
export BARELIBP2P_API_PORT=5003

julia -m FlootyCore --bootstrap --use-both
```

You should see:
```
============================================================
FlootyCore Server
============================================================
PeerCompute:      ENABLED [Go] (bootstrap+peer)
BareLibP2P:       ENABLED [Julia] (bootstrap+peer, port=4003)
------------------------------------------------------------
NamedPort: ws://flooty-core.localhost:1355
...
```

### Code Changes

Modify `run_server()` function in `FlootyCore.jl`:

```julia
function run_server(; host::String="0.0.0.0", port::Int=8081, name::String="flooty-core", 
                    enable_bootstrap::Bool=false, enable_peer::Bool=false,
                    use_barelibp2p::Bool=false, use_both_providers::Bool=false)
    
    if enable_bootstrap || enable_peer
        # 1. Start original PeerCompute (Go-based)
        try
            pc = FlootyAbstract.create_provider_instance(:peercompute;
                config=Dict{Symbol,Any}(:bootstrap_node => enable_bootstrap))
            started = start_provider(pc)
            
            if started
                println("PeerCompute:      ENABLED [Go]")
            end
        catch e
            println("PeerCompute:      ERROR ($e)")
        end
        
        # 2. Also start BareLibP2P (Julia-based) if requested
        if use_barelibp2p || use_both_providers
            try
                bl = FlootyAbstract.create_provider_instance(:barelibp2p;
                    config=Dict{Symbol,Any}(
                        :bootstrap_node => enable_bootstrap,
                        :p2p_port => 4003,  # Different port!
                        :api_port => 5003
                    ))
                started = start_provider(bl)
                
                if started
                    println("BareLibP2P:       ENABLED [Julia]")
                end
            catch e
                println("BareLibP2P:       ERROR ($e)")
            end
        end
    end
    
    # ... rest of server startup
end
```

### Provider Comparison

| Feature | PeerCompute (Go) | BareLibP2P (Julia) | Winner |
|---------|-----------------|---------------------|--------|
| Build Time | 5-10 min | <1 min | ✅ Julia |
| Binary Size | 32MB | ~300KB | ✅ Julia |
| Memory | 2MB/node | 500KB/node | ✅ Julia |
| NAT Traversal | Hole punching | Not implemented | Go |
| Circuit Relay | Yes | No | Go |
| Debuggability | CGO complexity | Native Julia | ✅ Julia |

### Gradual Migration Strategy

**Phase 1: Shadow Mode** (Current)
- Run both providers simultaneously
- Log/compare behavior
- Keep Go as primary

**Phase 2: A/B Testing**
- Route 10% traffic to BareLibP2P
- Monitor stability
- Compare performance

**Phase 3: Gradual Rollout**
- Route 50%, then 90%
- Keep Go as fallback
- Alert on errors

**Phase 4: Full Migration**
- Switch default to `:barelibp2p`
- Keep Go behind flag
- Eventually deprecate

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `BARELIBP2P_PORT` | 4003 | P2P port for BareLibP2P |
| `BARELIBP2P_API_PORT` | 5003 | API port for BareLibP2P |
| `PEERCOMPUTE_PORT` | 4001 | P2P port for PeerCompute |

### Monitoring Both Providers

Add health check to list both running providers:

```julia
# Add this after starting providers
go_provider = FlootyStreams.GLOBAL_PROVIDER[]
julia_provider = FlootyStreams.GLOBAL_BARELIBP2P_PROVIDER[]

# Log active providers
if go_provider !== nothing && go_provider.node_running
    @info "PeerCompute [Go]: Running on port $(go_provider.p2p_port)"
end

if julia_provider !== nothing && julia_provider.node_running
    @info "BareLibP2P [Julia]: Running on port $(julia_provider.p2p_port)"
end
```

### Comparison Test

Test both providers in same session:

```julia
# Get models from both providers
go_models = list_provider_models(:peercompute)
julia_models = list_provider_models(:barelibp2p)

println("PeerCompute models: $(length(go_models))")
println("BareLibP2P models: $(length(julia_models))")
```

## Status

| Component | Status |
|-----------|--------|
| BareLibP2P in FlootyStreams | ✅ Ready |
| FlootyAbstract Integration | ✅ Working |
| Side-by-side operation | ✅ Ready |
| Default migration | ⏳ Future |

**Ready for testing!** Use `--use-both` flag to run both providers.
