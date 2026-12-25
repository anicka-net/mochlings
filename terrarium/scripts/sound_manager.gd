extends Node

# Cozy procedural foley synthesizer for the terrarium.
#
# Every clip is synthesized in _ready() from pure GDScript math (sine sweeps,
# detuned partials, one-pole filtered noise bursts, gentle exponential
# envelopes) into 16-bit mono PCM AudioStreamWAV clips at 22050 Hz. There are
# no external audio files, so there is nothing to license and nothing to load.
#
# Headless safety: under `--headless` (DisplayServer "headless") the PCM
# buffers are still generated and validated exactly the same way, but no
# AudioStreamPlayer pool is created, so headless runs never touch an audio
# driver and never print audio errors. The play_* methods stay callable and
# keep their cooldown/mute semantics so tests can verify them offline.
#
# Presentation only: this node never observes the simulation directly. main.gd
# translates authoritative backend world-state deltas into play_* calls.

signal event_played(event: String)

const SAMPLE_RATE := 22050
# Cozy default playback volume (kept quiet so multi-creature worlds stay soft).
const COZY_VOLUME_DB := -10.0
const PLAYER_POOL_SIZE := 4
# All clips are peak-normalized to this target well below 0 dBFS, so no clip
# can clip the 16-bit range even after the deterministic pitch variation.
const PEAK_TARGET := 0.72

const EVENT_EAT := "eat"
const EVENT_PUSH_TOY := "push_toy"
const EVENT_ENGRAM_NEW := "engram_new"
const EVENT_DROP_OBJECT := "drop_object"
const EVENT_BIRTH := "birth"
const EVENT_PET := "pet"
const EVENT_TART := "tart"
const EVENT_CONCH := "conch"

const EVENT_NAMES: Array[String] = [
	EVENT_EAT, EVENT_PUSH_TOY, EVENT_ENGRAM_NEW, EVENT_DROP_OBJECT,
	EVENT_BIRTH, EVENT_PET, EVENT_TART, EVENT_CONCH,
]

# Per-event cooldowns (seconds): repeated authoritative deltas inside the
# window collapse into one cozy sound instead of spamming the mix.
const DEFAULT_COOLDOWNS: Dictionary = {
	EVENT_EAT: 0.35,
	EVENT_PUSH_TOY: 0.30,
	EVENT_ENGRAM_NEW: 0.60,
	EVENT_DROP_OBJECT: 0.25,
	EVENT_BIRTH: 1.0,
	EVENT_PET: 0.75,
	EVENT_TART: 0.50,
	EVENT_CONCH: 14.0,
}

# Deterministic pitch variation for the marimba ping: a fixed cycle, so the
# same interaction sequence always sounds the same (no runtime randomness).
const PUSH_TOY_PITCH_STEPS: Array[float] = [1.0, 1.06, 0.97, 1.03]

var _muted: bool = false
var _headless: bool = false
var _clips: Dictionary = {}
var _players: Array[AudioStreamPlayer] = []
var _next_player_idx: int = 0
var _cooldowns: Dictionary = {}
var _last_play_msec: Dictionary = {}
var _push_toy_pitch_idx: int = 0
var _ambient_day_player: AudioStreamPlayer = null
var _ambient_night_player: AudioStreamPlayer = null
var _ambient_night_mix: float = 0.0
var _ambient_event_timer: float = 9.0
var _ambient_rng := RandomNumberGenerator.new()


func _ready() -> void:
	_headless = str(DisplayServer.get_name()) == "headless"
	_cooldowns = DEFAULT_COOLDOWNS.duplicate()
	_ambient_rng.seed = 20261220
	_build_all_clips()
	if not _headless:
		_build_player_pool()
		_build_ambient_bed()


func set_ambient_night_mix(night_amount: float) -> void:
	_ambient_night_mix = clampf(night_amount, 0.0, 1.0)
	_update_ambient_volumes()


func _update_ambient_volumes() -> void:
	if _ambient_day_player == null or _ambient_night_player == null:
		return
	if _muted:
		_ambient_day_player.volume_db = -80.0
		_ambient_night_player.volume_db = -80.0
		return
	var day_gain := maxf(0.001, (1.0 - _ambient_night_mix) * 0.90)
	var night_gain := maxf(0.001, (0.20 + 0.80 * _ambient_night_mix) * 0.85)
	_ambient_day_player.volume_db = -26.0 + linear_to_db(day_gain)
	_ambient_night_player.volume_db = -28.0 + linear_to_db(night_gain)


func _build_ambient_bed() -> void:
	var day_buf := _build_ambient_day_loop()
	var day_wav := _to_wav(day_buf, PEAK_TARGET)
	day_wav.loop_mode = AudioStreamWAV.LOOP_FORWARD
	day_wav.loop_end = day_buf.size()
	_ambient_day_player = AudioStreamPlayer.new()
	_ambient_day_player.stream = day_wav
	add_child(_ambient_day_player)
	_ambient_day_player.play()

	var night_buf := _build_ambient_night_loop()
	var night_wav := _to_wav(night_buf, PEAK_TARGET)
	night_wav.loop_mode = AudioStreamWAV.LOOP_FORWARD
	night_wav.loop_end = night_buf.size()
	_ambient_night_player = AudioStreamPlayer.new()
	_ambient_night_player.stream = night_wav
	add_child(_ambient_night_player)
	_ambient_night_player.play()
	_update_ambient_volumes()


func _process(delta: float) -> void:
	if _headless or _muted:
		return
	# Sparse, quiet biological micro-events separated by long silences.
	_ambient_event_timer -= delta
	if _ambient_event_timer <= 0.0:
		var is_night := _ambient_night_mix > 0.45
		_ambient_event_timer = _ambient_rng.randf_range(11.0, 24.0) if is_night else _ambient_rng.randf_range(7.0, 17.0)
		_play_subtle_env_event(is_night)


func _play_subtle_env_event(is_night: bool) -> void:
	var p := _players[_next_player_idx % _players.size()]
	_next_player_idx += 1
	var buf := _alloc(0.85)
	var sr := SAMPLE_RATE
	if is_night:
		# Tender hollow glass/spore droplet whisper.
		var freqs := [329.63, 392.0, 493.88, 587.33]
		var f: float = freqs[_ambient_rng.randi() % freqs.size()]
		_add_sine(buf, 0, int(0.75 * sr), f, 0.28, 0.30, 0.14, 1.5)
		p.volume_db = COZY_VOLUME_DB - 15.0
	else:
		# Soft organic rustle or distant warm seed-pod resonance.
		if _ambient_rng.randf() < 0.5:
			var f := _ambient_rng.randf_range(220.0, 330.0)
			_add_sine(buf, 0, int(0.65 * sr), f, 0.24, 0.28, 0.08, 2.0)
		else:
			var rng := RandomNumberGenerator.new()
			rng.seed = _ambient_rng.randi()
			var lp := 0.0
			for i in range(int(0.42 * sr)):
				var t := float(i) / sr
				var env := sin(PI * t / 0.42)
				lp += 0.035 * (rng.randf_range(-1.0, 1.0) - lp)
				buf[i] += env * lp * 0.45
		p.volume_db = COZY_VOLUME_DB - 14.0
	p.stream = _to_wav(buf, PEAK_TARGET)
	p.pitch_scale = _ambient_rng.randf_range(0.95, 1.05)
	p.play()


# --- Public API -------------------------------------------------------------


func play_eat() -> bool:
	# Soft two-tap organic berry crunch: two short band-limited noise taps
	# over a warm low sine pop.
	return _play_event(EVENT_EAT, 1.0)


func play_push_toy() -> bool:
	# Gentle wooden marimba ping with deterministic pitch variation.
	var pitch: float = PUSH_TOY_PITCH_STEPS[_push_toy_pitch_idx % PUSH_TOY_PITCH_STEPS.size()]
	_push_toy_pitch_idx += 1
	return _play_event(EVENT_PUSH_TOY, pitch)


func play_engram_new() -> bool:
	# Delicate warm pentatonic sparkle for a newly formed memory.
	return _play_event(EVENT_ENGRAM_NEW, 1.0)


func play_drop_object() -> bool:
	# Soft cozy pop/thud for a caretaker object drop or spawn.
	return _play_event(EVENT_DROP_OBJECT, 1.0)


func play_birth() -> bool:
	# Warm three-note major-9th arpeggio (root, fifth, ninth) for a hatching.
	return _play_event(EVENT_BIRTH, 1.0)


func play_pet() -> bool:
	# Very soft low purr/warm hum while petting a Mochling.
	return _play_event(EVENT_PET, 1.0)


func play_tart() -> bool:
	# Short playful low "bloop" for tasting a tart pod.
	return _play_event(EVENT_TART, 1.0)


func play_conch_resonance() -> bool:
	# Quiet, warm oceanic resonance chord when a Mochling visits the Nautilus Arch.
	return _play_event(EVENT_CONCH, 1.0)


func set_muted(muted: bool) -> void:
	_muted = muted
	_update_ambient_volumes()


func is_muted() -> bool:
	return _muted


func toggle_muted() -> bool:
	_muted = not _muted
	return _muted


# Cooldown accessor/mutator. The defaults are already cozy; tests use this to
# exercise rate limiting quickly without real-time waits.
func set_event_cooldown(event: String, seconds: float) -> void:
	_cooldowns[event] = clampf(seconds, 0.0, 10.0)


func get_event_cooldown(event: String) -> float:
	return float(_cooldowns.get(event, DEFAULT_COOLDOWNS.get(event, 0.5)))


# Returns the generated clip for validation (works headless by design).
func get_clip(event: String) -> AudioStreamWAV:
	return _clips.get(event, null) as AudioStreamWAV


func is_headless() -> bool:
	return _headless


# --- Playback core ----------------------------------------------------------


func _play_event(event: String, pitch_scale: float) -> bool:
	if _muted:
		return false
	var now_msec := Time.get_ticks_msec()
	if _last_play_msec.has(event):
		var elapsed_ms: int = now_msec - int(_last_play_msec[event])
		if elapsed_ms < int(round(get_event_cooldown(event) * 1000.0)):
			return false
	_last_play_msec[event] = now_msec
	_drive_player(event, pitch_scale)
	event_played.emit(event)
	return true


func _drive_player(event: String, pitch_scale: float) -> void:
	if _players.is_empty():
		# Headless: the event is validated and rate-limited, there is simply
		# no audio driver to feed.
		return
	var stream: AudioStreamWAV = _clips.get(event, null) as AudioStreamWAV
	if stream == null:
		return
	var player := _players[_next_player_idx % _players.size()]
	_next_player_idx += 1
	player.stream = stream
	player.pitch_scale = pitch_scale
	player.volume_db = COZY_VOLUME_DB
	player.play()


func _build_player_pool() -> void:
	for i in range(PLAYER_POOL_SIZE):
		var player := AudioStreamPlayer.new()
		player.name = "FoleyPlayer%d" % i
		player.volume_db = COZY_VOLUME_DB
		add_child(player)
		_players.append(player)


# --- Procedural synthesis ---------------------------------------------------


func _build_all_clips() -> void:
	_register_clip(EVENT_EAT, _build_eat_buffer())
	_register_clip(EVENT_PUSH_TOY, _build_push_toy_buffer())
	_register_clip(EVENT_ENGRAM_NEW, _build_engram_new_buffer())
	_register_clip(EVENT_DROP_OBJECT, _build_drop_object_buffer())
	_register_clip(EVENT_BIRTH, _build_birth_buffer())
	_register_clip(EVENT_PET, _build_pet_buffer())
	_register_clip(EVENT_TART, _build_tart_buffer())
	_register_clip(EVENT_CONCH, _build_conch_buffer())


func _alloc(duration_sec: float) -> PackedFloat32Array:
	var buf := PackedFloat32Array()
	buf.resize(int(duration_sec * SAMPLE_RATE))
	buf.fill(0.0)
	return buf


func _register_clip(event: String, buf: PackedFloat32Array) -> void:
	var wav := _to_wav(buf, PEAK_TARGET)
	if wav != null:
		_clips[event] = wav


# Peak-normalize to `target` and encode as 16-bit little-endian mono PCM.
func _to_wav(buf: PackedFloat32Array, target: float) -> AudioStreamWAV:
	var peak := 0.0
	for v in buf:
		var a := absf(v)
		if a > peak:
			peak = a
	if peak <= 0.0 or is_nan(peak) or is_inf(peak):
		return null
	var scale := target / peak
	var bytes := PackedByteArray()
	bytes.resize(buf.size() * 2)
	for i in range(buf.size()):
		var s := buf[i] * scale
		# Hard clamp: no NaN, no inf, no 16-bit clipping, ever.
		if is_nan(s) or is_inf(s):
			s = 0.0
		s = clampf(s, -0.99, 0.99)
		bytes.encode_s16(i * 2, int(s * 32767.0))
	var wav := AudioStreamWAV.new()
	wav.format = AudioStreamWAV.FORMAT_16_BITS
	wav.mix_rate = SAMPLE_RATE
	wav.stereo = false
	wav.data = bytes
	return wav


# Add a decaying sine tone (optionally with one quiet harmonic) at `start`.
func _add_sine(buf: PackedFloat32Array, start: int, count: int, freq: float,
		gain: float, tau: float, harmonic_gain: float = 0.0,
		harmonic_ratio: float = 2.0) -> void:
	var attack_samples := maxi(1, int(0.0025 * SAMPLE_RATE))
	for i in range(count):
		var idx := start + i
		if idx >= buf.size():
			break
		var t := float(i) / SAMPLE_RATE
		var attack := 1.0
		if i < attack_samples:
			attack = float(i) / float(attack_samples)
		var env := attack * exp(-t / tau)
		var s := sin(TAU * freq * t)
		if harmonic_gain > 0.0:
			s += harmonic_gain * sin(TAU * freq * harmonic_ratio * t)
		buf[idx] += gain * env * s


# Add a soft one-pole low-pass filtered noise burst (deterministic seed).
func _add_noise_burst(buf: PackedFloat32Array, start: int, count: int,
		seed_value: int, gain: float, tau: float, lp_alpha: float) -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_value
	var lp := 0.0
	for i in range(count):
		var idx := start + i
		if idx >= buf.size():
			break
		var white := rng.randf_range(-1.0, 1.0)
		lp += lp_alpha * (white - lp)
		var t := float(i) / SAMPLE_RATE
		buf[idx] += gain * exp(-t / tau) * lp


# Add a pitch sweep (soft pop / bloop body).
func _add_sweep(buf: PackedFloat32Array, start: int, count: int,
		freq_start: float, freq_end: float, gain: float, tau: float) -> void:
	var phase := 0.0
	for i in range(count):
		var idx := start + i
		if idx >= buf.size():
			break
		var u := float(i) / float(maxi(1, count - 1))
		var freq := lerpf(freq_start, freq_end, u)
		phase += TAU * freq / SAMPLE_RATE
		var t := float(i) / SAMPLE_RATE
		buf[idx] += gain * exp(-t / tau) * sin(phase)


func _build_eat_buffer() -> PackedFloat32Array:
	var buf := _alloc(0.30)
	var sr := SAMPLE_RATE
	# Two soft taps of band-limited crunch.
	_add_noise_burst(buf, 0, int(0.060 * sr), 20261028, 0.55, 0.012, 0.28)
	_add_noise_burst(buf, int(0.085 * sr), int(0.050 * sr), 20261029, 0.50, 0.010, 0.28)
	# Warm low pop under the crunch.
	_add_sine(buf, 0, int(0.200 * sr), 132.0, 0.50, 0.050, 0.15, 2.0)
	return buf


func _build_push_toy_buffer() -> PackedFloat32Array:
	var buf := _alloc(0.55)
	var sr := SAMPLE_RATE
	# Wooden marimba ping: fundamental plus the characteristic ~4th partial,
	# which decays faster than the fundamental.
	_add_sine(buf, 0, int(0.520 * sr), 523.25, 0.55, 0.160)
	_add_sine(buf, 0, int(0.180 * sr), 523.25 * 4.0, 0.22, 0.055)
	# Faint detuned twin for warmth.
	_add_sine(buf, 0, int(0.300 * sr), 523.25 * 1.004, 0.14, 0.120)
	return buf


func _build_engram_new_buffer() -> PackedFloat32Array:
	var buf := _alloc(0.46)
	var sr := SAMPLE_RATE
	# Warm pentatonic sparkle: E6, G6, C7 staggered, each with a soft octave.
	_add_sine(buf, 0, int(0.22 * sr), 1318.51, 0.42, 0.050, 0.12, 2.0)
	_add_sine(buf, int(0.07 * sr), int(0.20 * sr), 1567.98, 0.38, 0.050, 0.12, 2.0)
	_add_sine(buf, int(0.14 * sr), int(0.30 * sr), 2093.00, 0.34, 0.060, 0.10, 2.0)
	return buf


func _build_drop_object_buffer() -> PackedFloat32Array:
	var buf := _alloc(0.24)
	var sr := SAMPLE_RATE
	# Cozy pop/thud: descending soft sweep plus a tiny muffled contact tick.
	_add_sweep(buf, 0, int(0.18 * sr), 300.0, 130.0, 0.60, 0.050)
	_add_noise_burst(buf, 0, int(0.012 * sr), 20261030, 0.30, 0.004, 0.50)
	return buf


func _build_birth_buffer() -> PackedFloat32Array:
	var buf := _alloc(1.35)
	var sr := SAMPLE_RATE
	# Warm major-9th arpeggio: root, fifth, ninth (C4, G4, D5), each a soft
	# sine with a quiet octave, overlapping into a gentle chord.
	_add_sine(buf, 0, int(0.95 * sr), 261.63, 0.50, 0.35, 0.18, 2.0)
	_add_sine(buf, int(0.16 * sr), int(0.85 * sr), 392.00, 0.45, 0.32, 0.16, 2.0)
	_add_sine(buf, int(0.32 * sr), int(0.80 * sr), 587.33, 0.40, 0.30, 0.14, 2.0)
	return buf


func _build_pet_buffer() -> PackedFloat32Array:
	var buf := _alloc(0.90)
	var sr := SAMPLE_RATE
	# Very soft purr: low hum amplitude-modulated at a rumble rate, plus a
	# whisper of filtered noise for fur texture.
	var count := int(0.88 * sr)
	var rng := RandomNumberGenerator.new()
	rng.seed = 20261031
	var lp := 0.0
	for i in range(count):
		var t := float(i) / sr
		# Fade in and out so petting never clicks.
		var fade := sin(PI * t / 0.88)
		var purr := (0.62 + 0.38 * sin(TAU * 23.0 * t)) * sin(TAU * 84.0 * t)
		var white := rng.randf_range(-1.0, 1.0)
		lp += 0.06 * (white - lp)
		buf[i] += fade * (0.55 * purr + 0.05 * lp)
	return buf


func _build_tart_buffer() -> PackedFloat32Array:
	var buf := _alloc(0.20)
	var sr := SAMPLE_RATE
	# Playful low bloop: quick upward lip-pop sweep with a fast decay.
	_add_sweep(buf, 0, int(0.14 * sr), 175.0, 330.0, 0.60, 0.070)
	return buf


func _build_conch_buffer() -> PackedFloat32Array:
	var dur := 2.4
	var buf := _alloc(dur)
	var sr := SAMPLE_RATE
	var n := buf.size()
	var rng := RandomNumberGenerator.new()
	rng.seed = 20261225
	var lp := 0.0
	for i in range(n):
		var t := float(i) / sr
		var env := sin(PI * clampf(t / dur, 0.0, 1.0))
		env = env * env
		lp += 0.015 * (rng.randf_range(-1.0, 1.0) - lp)
		# Warm hollow oceanic fifth (D3 + A3 + soft E4 harmonic) + gentle sea-shell wash
		var chord := (
			sin(TAU * 146.83 * t) * 0.26
			+ sin(TAU * 220.00 * t) * 0.16
			+ sin(TAU * 329.63 * t) * 0.07
		)
		buf[i] = env * (chord + lp * 0.35)
	return buf


func _build_ambient_day_loop() -> PackedFloat32Array:
	var dur := 8.0
	var buf := _alloc(dur)
	var sr := SAMPLE_RATE
	var n := buf.size()
	var rng := RandomNumberGenerator.new()
	rng.seed = 20261221
	var lp := 0.0
	var lp2 := 0.0
	for i in range(n):
		var t := float(i) / sr
		var swell := 0.55 + 0.45 * sin(TAU * t / dur)
		var white := rng.randf_range(-1.0, 1.0)
		lp += 0.018 * (white - lp)
		lp2 += 0.008 * (lp - lp2)
		# Soft sunlit hollow breeze + faint warm harmonic shimmer
		var hum := sin(TAU * 130.81 * t) * 0.025 + sin(TAU * 196.0 * t) * 0.016
		buf[i] = swell * (lp2 * 1.45 + hum)
	# Crossfade loop seam gently
	var seam := int(0.25 * sr)
	for i in range(seam):
		var a := float(i) / float(seam)
		buf[i] = buf[i] * a + buf[n - seam + i] * (1.0 - a)
	return buf


func _build_ambient_night_loop() -> PackedFloat32Array:
	var dur := 10.0
	var buf := _alloc(dur)
	var sr := SAMPLE_RATE
	var n := buf.size()
	var rng := RandomNumberGenerator.new()
	rng.seed = 20261222
	var lp := 0.0
	for i in range(n):
		var t := float(i) / sr
		var swell := 0.45 + 0.55 * sin(TAU * t / dur)
		lp += 0.009 * (rng.randf_range(-1.0, 1.0) - lp)
		# Very hushed deep-teal conservatory resonance
		var drone := sin(TAU * 98.0 * t) * 0.032 + sin(TAU * 146.83 * t) * 0.018
		buf[i] = swell * (lp * 0.85 + drone)
	var seam := int(0.30 * sr)
	for i in range(seam):
		var a := float(i) / float(seam)
		buf[i] = buf[i] * a + buf[n - seam + i] * (1.0 - a)
	return buf
