import numpy as np
import wave

# =============================================================================
# MASTER SETTINGS
# =============================================================================
np.random.seed(42)  # Fixed seed for reproducibility

sample_rate = 44100
tempo = 100
beat_len = 60 / tempo
bars = 48  # ~2 minutes at 100 BPM (48 bars * 4 beats * 0.6s = 115.2s + tail)
duration = bars * 4 * beat_len + 3.0  # +3 seconds for reverb tail
total_samples = int(duration * sample_rate)

# Stereo track buffer
track = np.zeros((2, total_samples), dtype=np.float32)

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def midi_to_hz(midi):
    """Convert MIDI note number to frequency in Hz."""
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))

def get_section(bar, total_bars):
    """Determine which section of the song we're in."""
    intro_end = 8
    build_end = 16
    main_end = 28
    breakdown_end = 36
    climax_end = 44
    
    if bar < intro_end:
        return "intro"
    elif bar < build_end:
        return "build"
    elif bar < main_end:
        return "main"
    elif bar < breakdown_end:
        return "breakdown"
    elif bar < climax_end:
        return "climax"
    else:
        return "outro"

def lerp(a, b, t):
    """Linear interpolation between a and b."""
    return a + (b - a) * max(0, min(1, t))

# =============================================================================
# SOUND GENERATORS (SYNTHESIZERS)
# =============================================================================

def kick_drum(dur=0.5, pitch_drop=180, punch=1.0):
    """Synthesizes a deep electronic kick drum using pitch modulation."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    pitch_env = np.exp(-t * 20) * pitch_drop + 45
    phase = np.cumsum(pitch_env) * 2 * np.pi / sample_rate
    amp_env = np.exp(-t * 6)
    return np.sin(phase) * amp_env * 0.8 * punch

def snare_drum(dur=0.25):
    """Synthesizes an electronic snare with noise and tone."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    
    # Noise component
    noise = np.random.uniform(-1, 1, len(t))
    noise = np.append([0], np.diff(noise))[:len(t)]
    noise_env = np.exp(-t * 25)
    noise_part = noise * noise_env
    
    # Tone component (body of snare)
    f = 180
    tone = np.sin(2 * np.pi * f * t)
    tone_env = np.exp(-t * 15)
    tone_part = tone * tone_env
    
    combined = (noise_part * 0.6 + tone_part * 0.7)
    return combined * 0.7

def hihat(dur=0.12, open_hat=False):
    """Synthesizes hi-hats using shaped white noise."""
    actual_dur = dur * 2.5 if open_hat else dur
    t = np.linspace(0, actual_dur, int(sample_rate * actual_dur), endpoint=False)
    noise = np.random.uniform(-1, 1, len(t))
    noise = np.append([0], np.diff(noise))[:len(t)]
    
    # High-pass character via derivative
    decay = 15 if open_hat else 35
    amp_env = np.exp(-t * decay)
    
    volume = 0.35 if open_hat else 0.18
    return noise * amp_env * volume

def clap(dur=0.2):
    """Synthesizes a hand clap sound."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    noise = np.random.uniform(-1, 1, len(t))
    
    # Multiple bursts for realistic clap
    burst_env = np.zeros_like(t)
    burst_times = [0.0, 0.01, 0.02, 0.035]
    for bt in burst_times:
        burst_env += np.exp(-(t - bt) * 30) * (t >= bt)
    
    return noise * burst_env * 0.5

def bass_synth(note, dur, filter_open=0.3):
    """Synthesizes a warm, punchy bass using sawtooth waves with lowpass."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    f = midi_to_hz(note)
    
    # Detuned saw waves for thickness
    saw1 = (t * f % 1) * 2 - 1
    saw2 = (t * (f * 1.003) % 1) * 2 - 1
    saw3 = (t * (f * 0.997) % 1) * 2 - 1
    wave_out = (saw1 + saw2 + saw3) / 3
    
    # Simple lowpass simulation via moving average
    kernel_size = int(20 * (1 - filter_open) + 5)
    kernel = np.ones(kernel_size) / kernel_size
    wave_out = np.convolve(wave_out, kernel, mode='same')
    
    # Envelope with slight attack
    attack = int(sample_rate * 0.01)
    env = np.ones_like(t)
    if len(t) > attack:
        env[:attack] = np.linspace(0, 1, attack)
    env *= np.exp(-t * 2)
    
    return wave_out * env * 0.5

def synth_pad(chord, dur, brightness=0.5):
    """Synthesizes a lush, warm chord using detuned sawtooth waves."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    wave_out = np.zeros_like(t)
    
    for note in chord:
        f = midi_to_hz(note)
        # Super-saw: 5 slightly detuned saw waves for extra thickness
        for detune in [-0.008, -0.004, 0, 0.004, 0.008]:
            saw = (t * (f * (1 + detune)) % 1) * 2 - 1
            wave_out += saw / 5
    
    # Attack and Release envelope
    attack = int(sample_rate * 0.8)
    release = int(sample_rate * 1.2)
    env = np.ones_like(t)
    if len(t) > attack + release:
        env[:attack] = np.linspace(0, 1, attack)
        env[-release:] = np.linspace(1, 0, release)
    
    # Lowpass filter - kernel size varies with brightness
    kernel_size = int(25 * (1 - brightness) + 5)
    kernel = np.ones(kernel_size) / kernel_size
    wave_out = np.convolve(wave_out, kernel, mode='same')
    
    return wave_out * env * 0.15

def pluck(note, dur, pan_variation=0):
    """Synthesizes a crystalline pluck/bell for melodies."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    f = midi_to_hz(note)
    
    # Harmonic series with decreasing amplitude
    wave_out = np.zeros_like(t)
    for harmonic in range(1, 6):
        wave_out += (1/harmonic) * np.sin(2 * np.pi * f * harmonic * t)
    
    env = np.exp(-t * 4)
    return wave_out * env * 0.22

def lead_synth(note, dur, vibrato_depth=0.002, vibrato_rate=5):
    """Synthesizes a singing lead with vibrato."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    base_f = midi_to_hz(note)
    
    # Add vibrato
    vibrato = np.sin(2 * np.pi * vibrato_rate * t) * vibrato_depth * base_f
    f = base_f + vibrato
    
    # Sawtooth wave with harmonics
    wave_out = np.zeros_like(t)
    for harmonic in range(1, 8):
        phase = 2 * np.pi * f * harmonic * t
        wave_out += (1/harmonic) * np.sin(phase)
    
    # Envelope with slower attack for smoothness
    attack = int(sample_rate * 0.05)
    env = np.ones_like(t)
    if len(t) > attack:
        env[:attack] = np.linspace(0, 1, attack)
    env *= np.exp(-t * 1.5)
    
    return wave_out * env * 0.25

def arp_note(note, dur):
    """Quick arpeggiator note with bright character."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    f = midi_to_hz(note)
    
    # Triangle-ish wave for clarity
    wave_out = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 2 * t)
    env = np.exp(-t * 6)
    return wave_out * env * 0.18

def riser(dur, start_freq=200, end_freq=2000):
    """Creates a rising sweep effect for transitions."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    
    # Frequency sweeps up
    freq_sweep = np.linspace(start_freq, end_freq, len(t))
    phase = np.cumsum(freq_sweep) * 2 * np.pi / sample_rate
    
    wave_out = np.sin(phase)
    # Amplitude builds up
    env = np.linspace(0, 1, len(t)) ** 2
    env *= np.exp(-t * 0.5)
    
    return wave_out * env * 0.3

def impact(dur=0.5):
    """Creates a cinematic impact/boom sound."""
    t = np.linspace(0, dur, int(sample_rate * dur), endpoint=False)
    
    # Low frequency sine burst
    f = 50
    wave_out = np.sin(2 * np.pi * f * t)
    wave_out += 0.5 * np.sin(2 * np.pi * (f * 0.5) * t)
    
    # Add some noise for texture
    noise = np.random.uniform(-1, 1, len(t))
    noise = np.append([0], np.diff(noise))[:len(t)]
    wave_out += noise * 0.3
    
    env = np.exp(-t * 8)
    return wave_out * env * 0.6

def add_audio(audio, start_time, pan=0.5, volume=1.0):
    """Mixes an audio array into the main stereo track at a specific time."""
    start_idx = int(start_time * sample_rate)
    end_idx = start_idx + len(audio)
    if end_idx <= total_samples and start_idx >= 0:
        # Trim audio if it goes past the end
        actual_len = min(len(audio), total_samples - start_idx)
        
        left_gain = np.cos(pan * np.pi / 2) * volume
        right_gain = np.sin(pan * np.pi / 2) * volume
        
        track[0, start_idx:start_idx + actual_len] += audio[:actual_len] * left_gain
        track[1, start_idx:start_idx + actual_len] += audio[:actual_len] * right_gain

# =============================================================================
# CHORD PROGRESSIONS & MELODIES
# =============================================================================

# Main progression in C minor with synthwave feel
# Cm9 -> Abmaj7 -> Ebmaj7 -> Bb6 (classic synthwave/cinematic progression)
chords_main = [
    [36, 43, 51, 55],      # Cm9
    [40, 47, 51, 55],      # Abmaj7
    [43, 50, 55, 59],      # Ebmaj7
    [46, 53, 57, 62],      # Bb6
]

# Alternative progression for variety
chords_alt = [
    [36, 43, 48, 55],      # Cm(add9)
    [39, 46, 53, 56],      # G#m7
    [43, 50, 55, 59],      # Ebmaj7
    [41, 48, 53, 57],      # Bbmaj7
]

# Bass line pattern (root notes with occasional fifths)
bass_pattern_main = [36, 40, 43, 46]  # Root notes of each chord
bass_pattern_var = [36, 38, 43, 44]   # Variation with passing tones

# Lead melody motifs (relative to chord root)
lead_motif_1 = [0, 3, 5, 7, 5, 3, 0, -2]  # Ascending/descending
lead_motif_2 = [7, 10, 12, 10, 7, 5, 3, 5]  # Higher register
lead_motif_3 = [0, 7, 12, 10, 7, 5, 7, 3]  # Arpeggiated

print("Composing synthwave track...")
print(f"Tempo: {tempo} BPM, Duration: ~{duration:.1f}s, Bars: {bars}")

for bar in range(bars):
    section = get_section(bar, bars)
    bar_time = bar * 4 * beat_len
    
    # Determine current chord based on section
    if section == "intro":
        chord_vol = 0.3 + 0.1 * (bar / 8)  # Fade in
        pad_brightness = 0.3
        use_chords = chords_main if bar < 4 else chords_alt
    elif section == "build":
        chord_vol = 0.5 + 0.2 * ((bar - 8) / 8)
        pad_brightness = 0.4
        use_chords = chords_main
    elif section == "main":
        chord_vol = 0.7
        pad_brightness = 0.5
        use_chords = chords_main if (bar // 4) % 2 == 0 else chords_alt
    elif section == "breakdown":
        chord_vol = 0.4
        pad_brightness = 0.35
        use_chords = chords_alt
    elif section == "climax":
        chord_vol = 0.8
        pad_brightness = 0.6
        use_chords = chords_main
    else:  # outro
        chord_vol = 0.6 - 0.3 * ((bar - 44) / 4)
        pad_brightness = 0.4
        use_chords = chords_main
    
    chord_idx = bar % len(use_chords)
    current_chord = use_chords[chord_idx]
    
    # Section intensity factor (0-1)
    intensity = {
        "intro": bar / 8,
        "build": 0.5 + 0.5 * ((bar - 8) / 8),
        "main": 0.8,
        "breakdown": 0.4,
        "climax": 1.0,
        "outro": 1.0 - 0.5 * ((bar - 44) / 4)
    }[section]
    
    # ==========================================================================
    # DRUMS
    # ==========================================================================
    
    # Kick pattern - more complex in main sections
    for beat in range(4):
        beat_time = bar_time + beat * beat_len
        
        if section in ["build", "main", "climax"]:
            # Four-on-the-floor with variations
            if beat in [0, 2]:
                add_audio(kick_drum(punch=1.0 + intensity * 0.3), beat_time, pan=0.5, volume=chord_vol)
            if beat == 1 and section == "climax":
                add_audio(kick_drum(), beat_time + beat_len * 0.5, pan=0.5, volume=0.7)
            if beat == 3 and section in ["main", "climax"]:
                add_audio(kick_drum(), beat_time + beat_len * 0.5, pan=0.5, volume=0.8)
        elif section == "breakdown":
            # Sparse kick in breakdown
            if beat == 0:
                add_audio(kick_drum(punch=0.8), beat_time, pan=0.5, volume=0.5)
        elif section == "intro":
            # Building kick pattern
            if beat == 0 and bar >= 4:
                add_audio(kick_drum(punch=0.7), beat_time, pan=0.5, volume=0.4 + 0.1 * (bar - 4) / 4)
    
    # Snare/clap on 2 and 4
    if section in ["build", "main", "climax"]:
        for beat in [1, 3]:
            snare_time = bar_time + beat * beat_len
            if section == "climax":
                # Layer snare and clap
                add_audio(snare_drum(), snare_time, pan=0.5, volume=0.6)
                add_audio(clap(), snare_time, pan=0.5, volume=0.4)
            else:
                add_audio(snare_drum(), snare_time, pan=0.5, volume=0.5)
    elif section == "breakdown":
        # Occasional snare hits
        if bar % 2 == 0:
            add_audio(snare_drum(), bar_time + 2 * beat_len, pan=0.5, volume=0.35)
    
    # Hi-hat patterns
    hat_density = {"intro": 0.3, "build": 0.6, "main": 1.0, "breakdown": 0.4, "climax": 1.0, "outro": 0.5}[section]
    
    for sixteenth in range(16):
        if np.random.random() < 0.7 * hat_density:
            hat_time = bar_time + sixteenth * (beat_len * 0.25)
            is_open = (sixteenth % 4 == 3) and section in ["main", "climax"]
            pan_pos = 0.4 + 0.2 * (sixteenth % 2)
            vol = 0.15 + 0.1 * intensity
            add_audio(hihat(open_hat=is_open), hat_time, pan=pan_pos, volume=vol)
    
    # Percussion fills at section transitions
    if bar in [7, 15, 27, 35, 43]:
        # Build-up fill
        for i in range(8):
            fill_time = bar_time + i * (beat_len * 0.5)
            add_audio(hihat(open_hat=True), fill_time, pan=0.5, volume=0.2 + 0.1 * i / 8)
    
    # ==========================================================================
    # BASS
    # ==========================================================================
    
    if section in ["build", "main", "climax"]:
        bass_note = bass_pattern_main[chord_idx] if section != "breakdown" else bass_pattern_var[chord_idx]
        
        # Bass plays on off-beats and roots
        for beat in range(4):
            beat_time = bar_time + beat * beat_len
            
            if beat == 0:
                # Root note held
                bass_dur = beat_len * 1.5 if section == "climax" else beat_len
                add_audio(bass_synth(bass_note, bass_dur, filter_open=0.4 + intensity * 0.3), 
                         beat_time, pan=0.5, volume=0.6 + intensity * 0.2)
            elif beat == 2 and section == "climax":
                # Fifth interval
                fifth_note = bass_note + 7
                add_audio(bass_synth(fifth_note, beat_len * 0.8, filter_open=0.5), 
                         beat_time, pan=0.5, volume=0.5)
            elif section == "main" and beat in [1, 3]:
                # Octave jumps
                octave_note = bass_note + 12
                add_audio(bass_synth(octave_note, beat_len * 0.4, filter_open=0.45), 
                         beat_time + beat_len * 0.5, pan=0.5, volume=0.4)
    
    # ==========================================================================
    # PADS
    # ==========================================================================
    
    # Play sustained chords (every 2 bars typically, but varies by section)
    play_pad = False
    pad_duration = 8 * beat_len
    
    if section == "intro":
        play_pad = (bar % 4 == 0)
        pad_duration = 4 * beat_len
    elif section == "build":
        play_pad = (bar % 2 == 0)
    elif section == "main":
        play_pad = True  # Continuous pads
        pad_duration = 8 * beat_len if bar % 2 == 0 else None
    elif section == "breakdown":
        play_pad = (bar % 4 == 0)
        pad_duration = 6 * beat_len
    elif section == "climax":
        play_pad = True
    elif section == "outro":
        play_pad = (bar % 4 == 0)
    
    if play_pad and pad_duration:
        # Add chord voicing spread across octaves
        chord_voicing = current_chord + [current_chord[2] + 12]
        pad_audio = synth_pad(chord_voicing, pad_duration, brightness=pad_brightness)
        # Slight stereo spread
        add_audio(pad_audio * 0.7, bar_time, pan=0.4, volume=chord_vol)
        add_audio(pad_audio * 0.7, bar_time, pan=0.6, volume=chord_vol * 0.9)
    
    # ==========================================================================
    # ARPEGGIOS
    # ==========================================================================
    
    arp_intensity = {"intro": 0.2, "build": 0.5, "main": 0.8, "breakdown": 0.3, "climax": 0.9, "outro": 0.4}[section]
    
    if arp_intensity > 0.3:
        arp_notes = current_chord + [current_chord[0] + 12, current_chord[2] + 12]
        
        for sixteenth in range(16):
            if np.random.random() < 0.6 + 0.4 * arp_intensity:
                note_time = bar_time + sixteenth * (beat_len * 0.25)
                
                # More musical arpeggio patterns
                pattern_type = (bar // 2) % 3
                if pattern_type == 0:
                    note_idx = sixteenth % len(arp_notes)
                elif pattern_type == 1:
                    note_idx = (len(arp_notes) - 1 - sixteenth) % len(arp_notes)
                else:
                    note_idx = (sixteenth * 2) % len(arp_notes)
                
                note = arp_notes[note_idx] + 12  # One octave up
                
                # Velocity variation
                velocity = 0.5 + 0.5 * ((sixteenth % 4) / 4)
                pan_pos = 0.2 + 0.6 * ((sixteenth % 3) / 2)
                
                add_audio(arp_note(note, 0.3), note_time, pan=pan_pos, volume=velocity * arp_intensity * 0.4)
    
    # ==========================================================================
    # LEAD MELODY
    # ==========================================================================
    
    if section in ["main", "climax"]:
        # Play lead melody phrases every 4 bars
        if bar % 4 == 0 or (section == "climax" and bar % 2 == 0):
            root_note = current_chord[0]
            
            # Choose motif based on bar position
            motif_choice = (bar // 4) % 3
            if motif_choice == 0:
                motif = lead_motif_1
            elif motif_choice == 1:
                motif = lead_motif_2
            else:
                motif = lead_motif_3
            
            # Play the motif over 2 bars
            for i, interval in enumerate(motif):
                note_time = bar_time + i * (beat_len * 0.5)
                note = root_note + interval + 12  # In higher register
                
                # Add some rhythmic variation
                duration_mult = 1.0 if i % 2 == 0 else 0.5
                vibrato = 0.003 if section == "climax" else 0.002
                
                lead_pan = 0.3 + 0.4 * (i % 2)
                add_audio(lead_synth(note, beat_len * duration_mult, vibrato_depth=vibrato), 
                         note_time, pan=lead_pan, volume=0.5 + 0.3 * intensity)
    
    # ==========================================================================
    # PLUCK ACCENTS
    # ==========================================================================
    
    if section in ["build", "main", "climax"]:
        # Occasional high pluck accents
        if bar % 2 == 0:
            accent_time = bar_time + 3 * beat_len
            accent_note = current_chord[2] + 24  # High fifth
            add_audio(pluck(accent_note, 0.8), accent_time, pan=0.7, volume=0.3 * intensity)
    
    # ==========================================================================
    # TRANSITION EFFECTS
    # ==========================================================================
    
    # Riser before major sections
    if bar in [7, 15, 27, 35]:
        riser_start = bar_time
        riser_dur = beat_len * 4
        add_audio(riser(riser_dur, 300, 3000), riser_start, pan=0.5, volume=0.3 + 0.2 * intensity)
    
    # Impact hit at section starts
    if bar in [8, 16, 28, 36]:
        add_audio(impact(0.8), bar_time, pan=0.5, volume=0.7)
    
    # Downlifter after climax
    if bar == 44:
        add_audio(riser(beat_len * 4, 2000, 100), bar_time, pan=0.5, volume=0.4)


# =============================================================================
# AUDIO EFFECTS (MIXING)
# =============================================================================

print("Applying effects and processing...")

# --- Stereo Delay (Ping-Pong Echo) ---
print("  - Applying ping-pong delay...")
delay_l = int(0.375 * beat_len * sample_rate)  # Dotted 8th
delay_r = int(0.5 * beat_len * sample_rate)     # Quarter note
feedback = 0.35

# Create delay buffers
delay_buffer_l = np.zeros(total_samples)
delay_buffer_r = np.zeros(total_samples)

for i in range(total_samples):
    delay_buffer_l[i] = track[0, i]
    delay_buffer_r[i] = track[1, i]

# Apply delays with feedback
for iteration in range(4):
    for i in range(delay_l, total_samples):
        delayed_l = delay_buffer_l[i - delay_l] * (feedback ** (iteration + 1))
        track[1, i] += delayed_l * 0.4  # Cross to right
    
    for i in range(delay_r, total_samples):
        delayed_r = delay_buffer_r[i - delay_r] * (feedback ** (iteration + 1))
        track[0, i] += delayed_r * 0.4  # Cross to left

# --- Subtle Reverb Simulation (All-pass network) ---
print("  - Adding room ambience...")
reverb_times = [int(0.01 * sample_rate), int(0.03 * sample_rate), int(0.07 * sample_rate)]
reverb_decay = 0.5

for rt in reverb_times:
    reverb_buf = np.zeros(total_samples)
    for i in range(rt, total_samples):
        reverb_buf[i] = (track[0, i] + track[1, i]) * 0.3 * (reverb_decay ** (rt / 1000))
    
    track[0] += reverb_buf * 0.15
    track[1] += reverb_buf * 0.15

# --- Compression (Simple RMS-based) ---
print("  - Applying bus compression...")
window_size = int(0.02 * sample_rate)  # 20ms window
threshold = 0.6
ratio = 3.0

for ch in range(2):
    compressed = np.copy(track[ch])
    for i in range(window_size, total_samples, window_size):
        window = track[ch][i-window_size:i]
        rms = np.sqrt(np.mean(window ** 2))
        
        if rms > threshold:
            gain_reduction = (threshold / rms) ** ((ratio - 1) / ratio)
            compressed[i:min(i+window_size, total_samples)] *= gain_reduction
    
    track[ch] = compressed

# --- EQ Simulation (High-pass to remove sub rumble) ---
print("  - Applying high-pass filter...")
hp_kernel = [1, -0.95]  # Simple first-order high-pass
for ch in range(2):
    track[ch] = np.convolve(track[ch], hp_kernel, mode='same')

# =============================================================================
# MASTERING
# =============================================================================

print("Mastering track...")

# Soft clipping with gentle knee
soft_knee = 0.1
for ch in range(2):
    track[ch] = np.sign(track[ch]) * np.where(
        np.abs(track[ch]) < (1 - soft_knee),
        np.abs(track[ch]),
        (1 - soft_knee) + (1 - (1 - soft_knee)) * np.tanh((np.abs(track[ch]) - (1 - soft_knee)) / soft_knee) * soft_knee
    )

# Final limiting
max_peak = np.max(np.abs(track))
if max_peak > 0.92:
    track *= 0.92 / max_peak

# Gentle overall compression for loudness
overall_gain = 0.85
track *= overall_gain

# Ensure no clipping
track = np.clip(track, -0.99, 0.99)

# =============================================================================
# EXPORT
# =============================================================================

print("Exporting WAV file...")

# Convert to 16-bit integer
out_interleaved = np.empty((total_samples * 2,), dtype=np.int16)
out_interleaved[0::2] = (track[0] * 32767).astype(np.int16)
out_interleaved[1::2] = (track[1] * 32767).astype(np.int16)

with wave.open("stunning_synthwave.wav", "wb") as f:
    f.setnchannels(2)
    f.setsampwidth(2)
    f.setframerate(sample_rate)
    f.writeframes(out_interleaved.tobytes())

print("=" * 60)
print("Done! 'stunning_synthwave.wav' has been created.")
print(f"  Sample Rate: {sample_rate} Hz")
print(f"  Duration: {duration:.2f} seconds ({duration/60:.2f} minutes)")
print(f"  Tempo: {tempo} BPM")
print(f"  Bars: {bars}")
print("=" * 60)