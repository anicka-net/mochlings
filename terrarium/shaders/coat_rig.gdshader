shader_type canvas_item;

// Coat tint for the painted cut-out rig.
// The rig parts are painted in neutral grey values (form shading + fur only); this shader
// re-colours them with the phenotype base/accent colours and the procedural coat pattern.
// Vertex modulate.a selects the part role while preserving full texture alpha (paint.a):
//   modulate.a >= 0.95 : torso/head & tail (dorsal coat pattern, soft underbelly)
//   0.75 <= a < 0.95   : legs (hip blends with flank pattern; lower paw grades to warm accent)
//   modulate.a < 0.75  : feathery ear plumes (no body blotches; warm accent root -> soft base tips)
// No glow, no time-driven terms: output depends only on phenotype, fatigue and geometry.

uniform vec4 base_color : source_color = vec4(1.0, 0.875, 0.827, 1.0);
uniform vec4 accent_color : source_color = vec4(1.0, 0.604, 0.635, 1.0);
uniform float pattern_seed = 42.0;
uniform float spot_scale = 0.17;
uniform float pattern_intensity : hint_range(0.0, 1.0) = 0.65;
uniform float fatigue_softness : hint_range(0.0, 1.0) = 0.0;
// Mid-grey value of the painted parts; shading is expressed relative to it.
uniform float paint_mid = 0.80;
uniform sampler2D pattern_mask : repeat_enable, filter_linear;
uniform bool has_pattern_mask = false;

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
	float lum = dot(paint.rgb, vec3(0.299, 0.587, 0.114));
	float shade = clamp(lum / paint_mid, 0.45, 1.02);

	// Domain warp breaks the hexagonal lattice into organic mottling (deterministic in pattern_seed).
	vec2 p = local_pos * spot_scale;
	vec2 warp = vec2(
		sin(p.y * 0.83 + pattern_seed * 0.71) + 0.5 * sin(p.x * 1.71 - pattern_seed * 0.23),
		sin(p.x * 0.67 - pattern_seed * 0.37) + 0.5 * sin(p.y * 1.53 + pattern_seed * 0.19)
	);
	float pattern_val = procedural_wave_pattern(p + warp * 0.9, pattern_seed);
	float edge_width = mix(0.12, 0.35, fatigue_softness);
	float proc_mask = smoothstep(0.15 - edge_width, 0.15 + edge_width, pattern_val);
	float spot_mask = proc_mask * pattern_intensity;
	if (has_pattern_mask) {
		// Deterministic UV shift from pattern_seed so siblings with distinct seeds show distinct markings.
		vec2 mask_uv = vec2(fract(UV.x + fract(pattern_seed * 0.317)), clamp(UV.y, 0.0, 1.0));
		vec4 m_sample = texture(pattern_mask, mask_uv);
		float authored = smoothstep(0.18, 0.72, m_sample.a * dot(m_sample.rgb, vec3(0.3333)));
		spot_mask = mix(proc_mask, authored, 0.62) * clamp(pattern_intensity * 1.15, 0.0, 1.0);
	}

	vec3 coat;
	if (modulate.a < 0.75) {
		// Ear plume: warm accent base/rachis grading into soft base-tinted feather tips; no body blotches.
		float spine = 1.0 - abs(UV.x - 0.5) * 2.0;
		float ear_grad = clamp(UV.y * 0.76 + 0.22 * spine, 0.28, 0.92);
		coat = mix(base_color.rgb, accent_color.rgb, ear_grad);
		shade = clamp(0.78 + (lum - paint_mid) * 0.72, 0.58, 0.98);
	} else if (modulate.a < 0.95) {
		// Leg: upper hip blends with torso pattern; lower ankle/paw shades softly toward accent.
		float hip_spot = spot_mask * smoothstep(0.52, 0.05, UV.y);
		float paw_tint = smoothstep(0.35, 0.95, UV.y) * 0.38;
		coat = mix(base_color.rgb, accent_color.rgb, max(hip_spot, paw_tint));
	} else {
		// Torso/head & tail: dorsal pattern, cleaner underbelly and snout tip.
		float dorsal = mix(0.18, 1.0, smoothstep(0.82, 0.42, UV.y)) * smoothstep(0.96, 0.74, UV.x);
		coat = mix(base_color.rgb, accent_color.rgb, spot_mask * dorsal);
	}

	COLOR = vec4(coat * shade * modulate.rgb, paint.a);
}
