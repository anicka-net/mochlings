shader_type canvas_item;

// Coat tint for the painted cut-out rig.
// The rig parts are painted in neutral grey values (form shading + fur only); this shader
// re-colours them with the phenotype base/accent colours and the procedural coat pattern.
// No glow, no time-driven terms: output depends only on phenotype, fatigue and geometry.

uniform vec4 base_color : source_color = vec4(1.0, 0.875, 0.827, 1.0);
uniform vec4 accent_color : source_color = vec4(1.0, 0.604, 0.635, 1.0);
uniform float pattern_seed = 42.0;
uniform float spot_scale = 0.17;
uniform float pattern_intensity : hint_range(0.0, 1.0) = 0.65;
uniform float fatigue_softness : hint_range(0.0, 1.0) = 0.0;
// Mid-grey value of the painted parts; shading is expressed relative to it.
uniform float paint_mid = 0.78;

varying vec2 local_pos;
varying vec4 modulate;

void vertex() {
	local_pos = VERTEX;
	modulate = COLOR;
}

float procedural_wave_pattern(vec2 p, float seed) {
	float a1 = seed * 0.137;
	float a2 = a1 + 1.047;
	float a3 = a1 + 2.094;
	float w1 = cos(dot(p, vec2(cos(a1), sin(a1))) * 3.14159);
	float w2 = cos(dot(p, vec2(cos(a2), sin(a2))) * 3.14159);
	float w3 = cos(dot(p, vec2(cos(a3), sin(a3))) * 3.14159);
	float val = (w1 + w2 + w3) / 3.0;
	val += 0.22 * sin(p.x * 0.7 + seed * 0.5) * cos(p.y * 0.7 - seed * 0.3);
	return val;
}

void fragment() {
	vec4 paint = texture(TEXTURE, UV);
	float shade = dot(paint.rgb, vec3(0.299, 0.587, 0.114)) / paint_mid;

	// Domain warp breaks the hexagonal lattice into organic mottling (deterministic in pattern_seed).
	vec2 p = local_pos * spot_scale;
	vec2 warp = vec2(
		sin(p.y * 0.83 + pattern_seed * 0.71) + 0.5 * sin(p.x * 1.71 - pattern_seed * 0.23),
		sin(p.x * 0.67 - pattern_seed * 0.37) + 0.5 * sin(p.y * 1.53 + pattern_seed * 0.19)
	);
	float pattern_val = procedural_wave_pattern(p + warp * 0.9, pattern_seed);
	float edge_width = mix(0.12, 0.35, fatigue_softness);
	float spot_mask = smoothstep(0.15 - edge_width, 0.15 + edge_width, pattern_val) * pattern_intensity;

	vec3 coat = mix(base_color.rgb, accent_color.rgb, spot_mask);
	COLOR = vec4(coat * shade, paint.a) * modulate;
}
