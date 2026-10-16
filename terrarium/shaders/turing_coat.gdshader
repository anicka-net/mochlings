shader_type canvas_item;

// Procedural Wave-Interference Coat Pattern Shader
// Procedurally generates decorative spot/stripe patterns and touch contact highlights

uniform vec4 base_color : source_color = vec4(1.0, 0.875, 0.827, 1.0);     // Warm pastel peach #FFDFD3
uniform vec4 accent_color : source_color = vec4(1.0, 0.604, 0.635, 1.0);   // Rose blush #FF9AA2
uniform float pattern_seed = 42.0;
uniform float spot_scale = 0.08;
uniform float pattern_intensity : hint_range(0.0, 1.0) = 0.65;
uniform float touch_contact_glow : hint_range(0.0, 1.0) = 0.0;             // Subtle decorative highlight during active touch contact
uniform float fatigue_softness : hint_range(0.0, 1.0) = 0.0;               // Contrast softener when sleepy

uniform vec2 body_center = vec2(0.0, 4.0);
uniform vec2 body_radii = vec2(25.0, 21.0);
uniform vec2 head_center = vec2(0.0, -11.0);
uniform vec2 head_radii = vec2(21.0, 21.0);

varying vec2 local_pos;

void vertex() {
	local_pos = VERTEX;
}

// Procedural multi-frequency planar wave interference pattern
float procedural_wave_pattern(vec2 p, float seed) {
	float a1 = seed * 0.137;
	float a2 = a1 + 1.047; // +60 deg
	float a3 = a1 + 2.094; // +120 deg
	
	vec2 d1 = vec2(cos(a1), sin(a1));
	vec2 d2 = vec2(cos(a2), sin(a2));
	vec2 d3 = vec2(cos(a3), sin(a3));
	
	// Superposition of planar waves forming decorative spots/stripes
	float w1 = cos(dot(p, d1) * 3.14159);
	float w2 = cos(dot(p, d2) * 3.14159);
	float w3 = cos(dot(p, d3) * 3.14159);
	
	float val = (w1 + w2 + w3) / 3.0;
	// Nonlinear harmonic perturbation
	val += 0.22 * sin(p.x * 0.7 + seed * 0.5) * cos(p.y * 0.7 - seed * 0.3);
	return val;
}

void fragment() {
	// Torso distance
	vec2 norm_body = (local_pos - body_center) / max(body_radii, vec2(1.0));
	float d_body = dot(norm_body, norm_body);
	
	// Head distance
	vec2 norm_head = (local_pos - head_center) / max(head_radii, vec2(1.0));
	float d_head = dot(norm_head, norm_head);
	
	float min_dist = min(d_body, d_head);
	
	// Anti-aliased outer silhouette
	if (min_dist > 1.04) {
		discard;
	}
	float alpha = smoothstep(1.02, 0.98, min_dist);
	
	// Multi-frequency wave pattern coat spots
	vec2 p = local_pos * spot_scale;
	float pattern_val = procedural_wave_pattern(p, pattern_seed);
	
	// Contrast modulation based on fatigue (tired = softer, dreamy contrast)
	float threshold = 0.15;
	float edge_width = mix(0.12, 0.35, fatigue_softness);
	float spot_mask = smoothstep(threshold - edge_width, threshold + edge_width, pattern_val);
	spot_mask *= pattern_intensity;
	
	vec4 col = mix(base_color, accent_color, spot_mask);
	
	// Plush toy rim shading (tactile felt volume)
	float rim = smoothstep(0.4, 1.0, min_dist);
	col.rgb = mix(col.rgb, col.rgb * 0.84, rim * 0.40);
	
	// Gentle belly shadow gradient on lower torso
	if (norm_body.y > 0.0 && d_body < 1.0) {
		float belly_grad = norm_body.y * 0.20;
		col.rgb = mix(col.rgb, accent_color.rgb * 0.80, belly_grad);
	}
	
	// Physical touch contact highlight (ambient surface reflection)
	if (touch_contact_glow > 0.01) {
		vec3 bloom_col = vec3(1.0, 0.78, 0.68);
		col.rgb = mix(col.rgb, bloom_col, touch_contact_glow * 0.35 * (1.0 - rim * 0.4));
	}
	
	col.a *= alpha;
	COLOR = col;
}
