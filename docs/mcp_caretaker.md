# MCP caretaker

The proposed MCP integration runs locally over stdio and forwards a small set of player actions to the existing authoritative TCP terrarium server on loopback. Player-facing observations must exclude privileged simulator labels; diagnostic telemetry must be accessed through a separate, clearly labelled tool. Do not confuse protocol tests with visual playability tests.

This design is a proposal until implementation and end-to-end validation land.
