using Test
using Dates
using JSON
using FlootyCore
using FlootyStreams
using FlootyWebSockets

@testset "httpapi message parsing" begin
    raw = JSON.parse("""{"role":"user","content":null,"tool_calls":null}""")
    msg = FlootyCore._parse_message(raw)
    @test msg.role == "user"
    @test msg.content == ""
    @test msg.tool_calls === nothing

    raw = JSON.parse("""{"role":"assistant","content":"hi"}""")
    msg = FlootyCore._parse_message(raw)
    @test msg.content == "hi"
    @test msg.tool_calls === nothing

    raw = JSON.parse("""
    {"role":"user","content":[
        {"type":"text","text":"hello"},
        {"type":"text","text":" world"}
    ]}
    """)
    msg = FlootyCore._parse_message(raw)
    @test msg.content == "hello world"

    raw = JSON.parse("""
    {"role":"assistant","content":"",
     "tool_calls":[{"id":"call_1","function":{"name":"lookup","arguments":"{\\"q\\":1}"}}]}
    """)
    msg = FlootyCore._parse_message(raw)
    @test length(msg.tool_calls) == 1
    @test FlootyStreams.FlootyAbstract.call_name(msg.tool_calls[1]) == "lookup"
end

@testset "zrok URL parsing" begin
    zrok2_line = "{\"msg\":\"access your zrok share at the following endpoints:\\n tbwwtic5o8va.shares.zrok.io\"}"
    @test FlootyCore._zrok_share_url(zrok2_line) ==
          "https://tbwwtic5o8va.shares.zrok.io"
    @test FlootyCore._zrok_share_url("https://abc.shares.zrok.io") ==
          "https://abc.shares.zrok.io"
    @test FlootyCore._zrok_share_url("not a share") == ""
end

@testset "client disconnect classification" begin
    @test FlootyCore._client_disconnected(
        Base.IOError("stream is closed or unusable", 0))
    @test FlootyCore._client_disconnected(Base.IOError("broken pipe", 0))
    @test FlootyCore._client_disconnected(
        Base.IOError("connection reset by peer", 0))
    @test !FlootyCore._client_disconnected(ErrorException("boom"))
end

@testset "chat error detection" begin
    @test FlootyCore._error_message("Error: no peer") == "no peer"
    @test FlootyCore._error_message("Error: ") == "provider error"
    @test FlootyCore._error_message("hello") === nothing
    @test FlootyCore._error_message(nothing) === nothing
end

@testset "membership secret resolution" begin
    explicit = FlootyCore.NodeConfig(membership_secret="explicit-secret")
    @test FlootyCore.membership_secret(explicit) == "explicit-secret"

    withenv("FLOOTY_MEMBERSHIP_SECRET" => "env-secret") do
        @test FlootyCore.membership_secret(FlootyCore.NodeConfig()) == "env-secret"
    end
end

@testset "hub command construction" begin
    no_key = FlootyCore._hub_command("/bin/flootyhub", FlootyCore.NodeConfig())
    @test !("--api-key" in no_key.exec)
    @test "--no-named-port" in no_key.exec
    i = findfirst(==("--parent-pid"), no_key.exec)
    @test i !== nothing
    @test no_key.exec[i + 1] == string(getpid())

    with_key = FlootyCore._hub_command(
        "/bin/flootyhub", FlootyCore.NodeConfig(hub_api_key="secret"))
    i = findfirst(==("--api-key"), with_key.exec)
    @test i !== nothing
    @test with_key.exec[i + 1] == "secret"
    @test "--no-named-port" in with_key.exec
end

@testset "zrok name selection" begin
    @test FlootyCore._zrok_name_selection("myapp") == "public:myapp"
    @test FlootyCore._zrok_name_selection("public:myapp") == "public:myapp"
    @test FlootyCore._zrok_name_selection("custom:myapp") == "custom:myapp"
    @test FlootyCore._zrok_name_selection("") == ""
end

@testset "zrok name command" begin
    mktempdir() do dir
        path = joinpath(dir, "zrok2")
        write(path, "#!/bin/sh\nexit 0\n")
        chmod(path, 0o755)
        cmd = FlootyCore._zrok_command(
            FlootyCore.NodeConfig(zrok_bin=path, zrok_name="myapp"))
        i = findfirst(==("-n"), cmd.exec)
        @test i !== nothing
        @test cmd.exec[i + 1] == "public:myapp"
    end
end

@testset "router target selection" begin
    router = FlootyStreams.RouterProvider()
    @test FlootyStreams._router_target(router, "hub:model-a") == (:local, "model-a")
    @test FlootyStreams._router_target(router, "p2p:peer/model-a") ==
          (:remote, "p2p:peer/model-a")
    @test FlootyStreams._router_target(router, "compute:model-a") ==
          (:remote, "compute:model-a")
end

@testset "protocol message shapes" begin
    chunk = FlootyWebSockets.StreamChunkEvent("stream_chunk", "hi", "", "session-1", now())
    @test chunk.session_id isa String
    @test chunk.thinking == ""

    saved = FlootyWebSockets.SaveSessionsResponse("save_complete", 1, now())
    roundtrip = FlootyWebSockets.deserialize_message(FlootyWebSockets.serialize_json(saved))
    @test roundtrip isa FlootyWebSockets.SaveSessionsResponse
end
