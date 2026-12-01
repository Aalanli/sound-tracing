# Sound tracing: design

A library that turns a record of what a pianist does (forces on keys and
pedals over time) into the sound a grand piano would make in a room. The
overtones, decay, sympathetic resonance and reverberation come out of physical
models, not out of recordings.

Units are SI everywhere: metres, kilograms, seconds, newtons, pascals.

## 1. Pipeline

```
 MIDI file                         forces on keys and pedals
     │ touch                               │
     └──────────────► Performance ◄────────┘
                           │
                           ▼
                      ┌────────┐
                      │ Action │   key and pedal mechanics
                      └────────┘
                           │  hammer strikes, damper lifts, keybed impacts
                           ▼
   ┌────────┐  F_H   ┌─────────┐  F_B   ┌────────────┐
   │ Hammer │◄──────►│ Strings │◄──────►│ Soundboard │    one coupled simulation
   └────────┘        └─────────┘        └────────────┘
                                              │  board motion
                                              ▼
                                         Radiation      source signals with direction
                                              │
                                              ▼
                                            Room        impulse responses, convolution
                                              │
                                              ▼
                                            Sound       one channel per microphone
```

How the parts influence each other:

| Link | Direction | Why |
|---|---|---|
| Action to hammer | one-way | The escapement releases the hammer before impact. The string only learns the hammer's speed. |
| Hammer and string | two-way, strong, nonlinear | The felt is in contact for 0.5 to 4 ms while waves return from the string ends. |
| String and soundboard | two-way, weak | The board's impedance at the bridge is about 500 times the string's. The small leak sets every decay time and is the only path between strings. |
| Pedals to strings | one-way | They change which strings are damped and how the hammer meets them. |
| Soundboard to air | one-way | Air loading on the board is folded into the board's loss factor. |
| Piano to room | one-way, linear | The room does not affect the piano, so it reduces to impulse responses computed once per scene. |

Code map:

| Stage | Module | In | Out |
|---|---|---|---|
| Touch | `touch` | `MidiPerformance`, `[touch]` | `Performance` |
| Action | `action` | `Performance` | `ActionOutput` |
| Model | `instrument::build` | `Config` | `PianoModel` |
| Solver | `instrument::solver` | `PianoModel`, `ActionOutput` | `InstrumentOutput` |
| Room | `room` | `InstrumentOutput`, `[room]` | pressure per microphone |
| Whole pipeline | `Synthesizer` | `Performance` or MIDI | `Sound` |
| Evaluation | `metrics`, `harness` | dataset of MIDI and audio pairs | reports |

The types passed between stages live in `src/stage.rs`; the configuration in
`src/config/`.

## 2. Input: `Performance`

```rust
pub enum Channel { Key(u8), Pedal(Pedal) }        // Key: MIDI number, 21 (A0) ..= 108 (C8)
pub enum Pedal { Sustain, Sostenuto, UnaCorda }
pub struct ForceSample { pub t: f64, pub force: f32 }   // seconds, newtons
pub struct PressWindow { pub channel: Channel, pub samples: Vec<ForceSample> }
pub struct Performance { pub windows: Vec<PressWindow> }
```

- Force is downward, never negative, measured at the front playing surface of
  a key or at the tip of a pedal.
- Inside a window the force is linearly interpolated between samples. Outside
  every window it is zero.
- Windows on one channel do not overlap. Windows are sorted by start time.
- A window is a storage unit, not a note. Splitting a window at a sample must
  not change the output. Note start, loudness and note end are derived from
  the force by the action model.
- Timestamps may be irregular: dense during an attack (1 ms or finer), two
  samples for a long hold.

## 3. Touch: MIDI to forces

MIDI gives a velocity and two timestamps per note. `[touch]` defines the force
profile each note is played with.

For a note `(key, velocity, start, end)`:

1. Target hammer speed `v* = hammer_velocity(velocity)`.
2. Attack: `F(t) = F_p · g(t)` with the shape `g` chosen by `attack_shape`
   (constant after a rise of `attack_rise_s`; a linear ramp from zero; or a
   half-sine pulse of twice `attack_rise_s`, after which the key coasts). With
   `calibrate = true` the peak `F_p` is found by bisection on the action model
   of that key so that the hammer reaches `v*`; results are cached per key and
   velocity. With `calibrate = false`, `F_p = peak_force_n(velocity)`.
3. The attack lasts until the key lands on the keybed. The force then falls to
   `hold_force_n` (or the attack's peak, if that is smaller, so that soft
   notes are held softly) over `settle_s`, stays there until the note-off,
   and ramps to zero over `release_s`. The key takes about 0.1 s to rise far
   enough for the damper to land. With `release_reference = "damper_down"`
   (the default, right for recording pianos) the release starts early by that
   time, taken from the action model, so that the damper lands at the
   note-off; with `"key_release"` the release starts at the note-off. A note
   shorter than about 90 ms is let go as soon as its key has landed and its
   damper still comes down late, by 40 to 50 ms for the 40 ms notes of fast
   passages.
4. Timing. With `onset_reference = "hammer_strike"` (right for recording
   pianos such as the Disklavier, hence for MAESTRO) the force starts early by
   the action's travel time, known from the calibration run, so that the
   hammer hits the string at the note-on time. With `"key_start"` the force
   starts at the note-on time.
5. A repeated note on the same key: the earlier note is shortened only as far
   as needed for the key to rise past the repetition point, and the new
   attack is solved from the position and speed the key actually has, so the
   hammer speed stays right. A repeat faster than the action can manage
   strikes late (middle C repeats on time up to about 14 Hz at mezzo forte,
   6 Hz at pianissimo); a note that could only sound after the next note on
   its key is due is left out. Windows of one key never overlap.

Pedal controllers (64 sustain, 66 sostenuto, 67 una corda) map to foot force
through a curve per pedal; steps are ramped over `ramp_s`.

All times are shifted by `lead_in_s` (more, if the first notes need it) so
that their key travel fits; `Synthesizer::render_midi` removes the lead-in
from the sound, so sample 0 of the output is MIDI time zero.

## 4. Action

Each key that receives force is simulated as two bodies, key and hammer, at a
fixed step (`time_step_s`, 0.1 ms).

Key position `x` runs from 0 (rest) to `key_dip_m`. While the hammer is
carried by the key ("engaged") the hammer position is `h = r·x`, with lever
ratio `r` such that the hammer is `let_off_distance_m` short of the string
when the key reaches the let-off point, `let_off_key_fraction` of the dip
(`r` is 4.9 with the defaults).

```
engaged:   (m_key + r²·m_hammer)·ẍ = F(t) − F_bal − F_fric·sign(ẋ) − F_stops
released:   m_key·ẍ                = F(t) − F_bal − F_fric·sign(ẋ) − F_stops
F_bal = (down_weight + up_weight)/2,   F_fric = (down_weight − up_weight)/2
```

- A resting key starts to move when `F > down_weight`; a depressed key rises
  when `F < up_weight`.
- `F_stops` is a one-sided spring and damper at `x = key_dip_m` (keybed
  felt). The felt at `x = 0` only brakes the rising key and then holds it at
  rest; a rebound there made strike times depend on chance.
- Let-off: at the let-off point the hammer leaves with speed `v_H = r·ẋ` and
  flies the remaining `let_off_distance_m` under gravity. If it arrives, a
  `HammerStrike { key, time, velocity }` is emitted; if it is too slow it
  falls back and the press is silent.
- Repetition: after let-off the hammer cannot be thrown again until the key
  has risen above `repetition_reset · key_dip_m`, where the key picks the
  hammer up again (an inelastic coupling that conserves momentum).
- Keybed impact: when the key first reaches `key_dip_m` with speed `ẋ`, a
  `KeybedImpact` with impulse `thump.transfer · m · ẋ` is emitted.
- Damper lift from the key: `clamp((x/dip − lift_start)/(lift_end − lift_start), 0, 1)`.

Pedals are a spring between stops, followed with a time constant:
`p_target = clamp((F − rest_force)/(full_force − rest_force), 0, 1)`.

- Sustain lift: `clamp((p − sustain_lift_start)/(sustain_lift_end − sustain_lift_start), 0, 1)`.
- Sostenuto: when `p` rises through `sostenuto_threshold` it latches every
  damper that is up at that moment, whether lifted by its key or by the
  sustain pedal, as on a real piano; latched dampers stay up until `p` falls
  back below the threshold.
- Una corda: the shift equals the pedal position.

The lift reported per key is the maximum of key lift, sustain lift and latch.
Envelopes are stored sparsely (a breakpoint only where the value changes).

## 5. Instrument model (`instrument::build`)

Everything here is computed once from the configuration.

### 5.1 Strings

For each key the configuration gives speaking length `L`, core diameter `d`,
wrap mass ratio and the number of strings (1 to 3).

```
μ  = wrap_ratio · ρ · π·d²/4            mass per length
EI = E · π·d⁴/64                        bending stiffness (core only)
f₀ = (1/2L)·√(T/μ),   B = π²·EI/(T·L²)
fₙ = n·f₀·√(1 + B·n²)                   partial frequencies, stiff string with pinned ends
```

The tension `T` is solved so that the first partial `f₁` equals the frequency
assigned by the tuning (5.2), offset per string by a random mistuning with
standard deviation `unison_detune_cents`. Modes are kept while
`fₙ ≤ max_frequency_hz` and `n ≤ max_partials`.

Decay rate of mode n with the damper up: `σₙ = σ₀ + σ₁·ωₙ²` (internal and air
losses only; the loss into the soundboard emerges from the coupling in 6).

With `horizontal_polarization` each string is simulated twice. The vertical
polarization couples fully to the board (`γ = 1`), the horizontal one weakly
(`γ = horizontal_bridge_coupling`) and slightly detuned. The hammer drives
them with weights `cos θ` and `sin θ`, `θ = strike_angle_deg`.

### 5.2 Tuning

`stretch = "partial_matching"` imitates a tuner:

1. Keys `temperament_low_key ..= temperament_high_key` get equal-tempered
   first partials from `a4_hz`.
2. Upwards, each key is tuned to the key an octave below so that partial
   `treble_match[0]` of the lower note equals partial `treble_match[1]` of the
   upper one (2:1 by default).
3. Downwards, each key is tuned to the key an octave above with `tenor_match`
   (4:2), and below `bass_break_key` with `bass_match` (6:3). With the low
   inharmonicity of a concert-grand bass the choice of partials sets the bass
   stretch: 6:3 puts A0 about 4 cents flat, 12:6 about 15. The MAESTRO
   recordings measure about 5 cents flat in the lowest register.

Because partials of stiff strings are sharp, this stretches the scale, and it
puts shared partials of octaves on top of each other, which sympathetic
resonance depends on. `stretch = "equal_temperament"` skips the matching.

**Coupled tuning.** The rule places the partials of a string with rigid ends.
On the instrument the string ends on the bridge, and the reactive part of the
bridge's response moves every partial: a board that is spring-like at that
frequency lowers it, a mass-like one raises it, by several cents near a board
resonance. A tuner tunes what sounds, so with `coupled = true` (the default)
each key is retuned until the partial named by `coupled_partial` sounds on its
target with the strings of the key moving together: the 6th partial in the
bass and the 4th in the tenor, which is what the rule listens to there, and
the fundamental from key 57 up. The condition, at the complex frequency
`s = iω_t − σ`, is

```
1/R_pp(s) + Σ_{strings of the key} S(s) = 0
S(s) = γ²·[ T/L + μ·s²·Σₙ (2cₙ²/L)·(ωₙ² + 2σₙs)/(s² + 2σₙs + ωₙ²) ]
```

where `S` is the dynamic stiffness a string presents to the bridge (it tends
to `T·k·cot(kL)` for an ideal string) and `R_pp` is the receptance of the
board at the key's bridge point, loaded by all other strings the way the
solver treats them: tension stiffness for damped strings, full dynamics for
the top keys without dampers. In the solver the tuned partial then sounds
within 0.1 cent of its target on all 88 keys of the default piano.

What the correction cannot do:

- It moves the whole string, so the other partials move by the same interval.
- The strings of a note can also move against each other, which hardly moves
  the bridge; that motion (the aftersound) sounds at the rigid-end frequency,
  so it sits off the target by the size of the correction.
- With the sustain pedal down every string loads the board dynamically and
  the pull changes, by up to several cents.
- Where a board resonance lies on the target, the sounding mode is as much
  board as string and no tension places it; such a key keeps its rigid-end
  tuning (`coupled_min_string_share`). The default board has none; a plate
  without the bridge factor and with half the damping has 14.

### 5.3 Hammers

A mass on a nonlinear spring with hysteresis:

```
F = K·ξᵖ·(1 + μ_h·ξ̇)   for ξ > 0, else 0
```

One hammer has one contact per physical string of its key. The contacts share
the stiffness, `Kᵢ = (K/n)·(1 + irregularity·εᵢ)` with `εᵢ` uniform in [−1, 1].
With the una corda down, a three-string hammer misses its first string (scale
0) and meets the others with softer felt (`una_corda_softening`); one- and
two-string hammers only get the softer felt.

### 5.4 Dampers

A damper is a viscous resistance `R` spread over a length `ℓ` of string
centred at `x_D`. The extra decay rate of mode n with the damper down is

```
σₙᴰ = (R/(μ·L)) · [ 1/2 − cos(2·kₙ·x_D)·sin(kₙ·ℓ)/(2·kₙ·ℓ) ],   kₙ = n·π/L
```

Mode-to-mode coupling through the damper is ignored. Keys above
`last_damped_key` have no damper.

### 5.5 Soundboard

A rectangular, simply supported, orthotropic plate; grain along y, ribs along
x, smeared into stiffness and mass.

```
D_y = E_L·h³ / (12·(1 − ν_LR·ν_RL)),   ν_RL = ν_LR·E_R/E_L
D_x = (bending stiffness of one rib plus the plate strip above it) / rib_spacing
H   = ν_RL·D_y + 2·G·h³/12
m″  = ρ·h + ρ·rib_width·rib_height / rib_spacing

Φᵢⱼ(x,y) = sin(i·π·x/Lx)·sin(j·π·y/Ly)
ωᵢⱼ²     = (π⁴/m″)·[ D_x·(i/Lx)⁴ + 2·H·(i/Lx)²·(j/Ly)² + D_y·(j/Ly)⁴ ]
modal mass = m″·Lx·Ly/4,   decay = η(f)·ω/2
```

`D_x` is the stiffness of the T-section about its own neutral axis: the rib
with modulus `E_L`, the plate strip with `E_R/(1 − ν_LR·ν_RL)`, each with its
parallel-axis term. Modes are kept up to `max_frequency_hz`, at
most `max_modes` (lowest first). Each key has one bridge point at
`(bridge_x(key)·Lx, bridge_y(key)·Ly)`; all strings of the key attach there.

The default plate and rib dimensions are effective values, chosen so that the
simply supported rectangle lands on figures from the literature: first mode
of the bare plate at 47 Hz, modal density of about 0.05 modes per Hz, point
impedance of about 800 to 1100 kg/s. The ribs are larger than real ones
because they also stand in for the clamped rim.

The strings do not meet the plate directly but through the bridge, a stiff
beam the plate model lacks. `bridge_impedance_factor` (2 by default) stands
in for it: the mode shape values at the bridge points are divided by its
square root, a lever between string and board that divides the mobility the
strings see by the factor. Both it and the loss factor (3 to 6 %, the upper
part of the measured range) were set with the evaluation harness: with the
strings straight on a lightly damped plate, the board pulled notes in the
middle of the keyboard up to 13 cents off pitch, 14 keys could not be tuned
at all, and partials decayed 1.5 times too fast.

### 5.6 Radiation

The board is cut into `panels_x × panels_y` panels. Each panel is a point
source at its centre that sends a different signal into each of a set of
directions; a pair (panel, direction) is one `SourceDescriptor`.

For a panel, a unit direction `d` above the board and board mode m with
wavenumber `k = ωₘ/c` in air:

```
Dₘ(d) = ∫∫_panel Φₘ(x,y) · exp( i·k·(d_x·(x − x_c) + d_y·(y − y_c)) ) dx dy

accel_weight    =  (ρ₀/2π)·Re Dₘ
velocity_weight = −(ρ₀/2π)·ωₘ·Im Dₘ
signal(t) = Σₘ accel_weight·äₘ(t) + velocity_weight·ȧₘ(t)        [Pa·m]
```

This is the far field of a baffled plate (Rayleigh integral), with each mode's
phase factor evaluated at the mode's own frequency. The pressure at distance
`r` in direction `d` is `signal(t − r/c)/r`. Directions below the board mirror
those above, multiplied by `underside_gain` (−1: a free plate, whose two sides
are in antiphase).

## 6. Coupled solver (`instrument::solver`)

All strings and the board advance together at `sample_rate × oversampling`,
with time step `dt`.

### 6.1 Equations

String `s` is attached at bridge point `p`, where the board displacement is
`w_p = Σⱼ Φⱼ(p)·aⱼ`. Its displacement is written as a rigid tilt that follows
the bridge plus fixed-end modes, with x measured from the agraffe:

```
u(x,t) = γ·(x/L)·w_p(t) + Σₙ qₙ(t)·sin(kₙ·x),      kₙ = n·π/L
```

Lagrange's equations for this choice give

```
string:  q̈ₙ + 2σₙ·q̇ₙ + ωₙ²·qₙ = (2/(μL))·hₙ·F_s − (2·γ·cₙ/L)·ẅ_p
board:   Mⱼ·(äⱼ + 2σⱼ·ȧⱼ + ωⱼ²·aⱼ) = Σ_p Φⱼ(p)·G_p
G_p = Σ_{s at p} γ·[ −μ·γ·(L/3)·ẅ_p − μ·Σₙ cₙ·q̈ₙ − (T/L)·γ·w_p + (x_H/L)·F_s ]

cₙ = ∫₀ᴸ (x/L)·sin(kₙx) dx = (−1)ⁿ⁺¹·L/(n·π),      hₙ = sin(kₙ·x_H)
```

`F_s` is the hammer force on the string. The mass and stiffness matrices of
this system are symmetric and positive, so it conserves energy apart from the
damping terms: energy only moves between hammer, strings and board.

### 6.2 Time stepping

Every mode (string or board) with frequency ω and decay σ is advanced by

```
q⁺ = a₁·q − a₂·q⁻ + b·f
a₁ = 2·e^(−σ·dt)·cos(dt·√(ω² − σ²)),   a₂ = e^(−2σ·dt),   b = dt²·(1 + a₂)/2
```

This is the centred-difference scheme for a damped oscillator with its
stiffness and damping pre-warped so that a free mode rings at exactly ω and
decays at exactly σ: no numerical dispersion, so partials stay in tune.

Substituting the string update into `G_p` removes the unknown accelerations.
The rigid-tilt mass `μ·γ²·L/3` is set to the part the retained modes can
represent, `μ·γ²·Σₙ (2cₙ²/L)·(bₙ/dt²)`, so that it cancels and the board
update is explicit:

```
G_p = Σ_{s at p} γ·[ −(μ/dt²)·Σₙ cₙ·((a₁ₙ − 2)·qₙ + (1 − a₂ₙ)·qₙ⁻)
                     − (T/L)·γ·w_p
                     + F_s·( x_H/L − Σₙ (2cₙ/L)·(bₙ/dt²)·hₙ ) ]
```

One step, with every quantity at step n unless marked:

1. `G_p` without the hammer terms, for every bridge point with an awake string.
2. Board: `aⱼ⁺ = A₁ⱼ·aⱼ − A₂ⱼ·aⱼ⁻ + (Bⱼ/Mⱼ)·(Σ_p Φⱼ(p)·G_p + keybed pulses)`.
3. Hammer forces `F_s` for hammers in contact (6.3), solved together and
   including the board's reaction, which enters through the precomputed
   matrix `Y = Φ·diag(B/M)·Φᵀ` over the bridge points; the board step is
   corrected by the hammer terms of `G_p`.
4. Board acceleration at the bridge: `W_p = Σⱼ Φⱼ(p)·(aⱼ⁺ − 2aⱼ + aⱼ⁻)/dt²`.
5. Strings: `qₙ⁺ = a₁ₙ·qₙ − a₂ₙ·qₙ⁻ + bₙ·( (2/(μL))·hₙ·F_s − (2γcₙ/L)·W_p )`.
6. Source signals from `äⱼ`, `ȧⱼ` (centred differences) and the radiation
   weights; low-pass and decimate to the output rate.

The scheme is the Störmer-Verlet scheme of the coupled system, so it has a
conserved discrete energy (`Simulation::energy`; the tests hold it to 2e-13
over 1.5 s without losses) and is stable while every mode frequency stays
below the limit `ω̃·dt < 2`. The solver refuses models whose highest mode
exceeds 0.45 of the internal sample rate, and checks the stability condition
of the coupled system exactly, which also rejects a board too light for its
strings.

### 6.3 Hammer contact

A strike starts at its time (to sub-sample accuracy) with the hammer touching
the string at speed `v`. For contact i, `ξ = η − Σ w·u(x_H)` over the
polarizations of its string, with `u(x_H) = γ·(x_H/L)·w_p + Σₙ hₙ·qₙ`. The
force must be solved implicitly in the step, because the felt is stiff against
the string's point impedance: the string displacement at the next step depends
linearly on `F` through `Σₙ bₙ·(2/(μL))·hₙ²`, which leaves a small monotone
nonlinear system per hammer (Newton iteration). The force of a step is the
discrete gradient of the felt's elastic energy between the compressions one
step before and one step after, plus the hysteresis term, clamped at zero;
this makes the energy balance of a strike exact (hammer energy lost equals
string energy gained plus hysteresis loss). The hammer is removed once it is
`hammer_release_distance_m` clear of its strings; a new strike on a key
replaces a hammer still in play.

Una corda: the shift at the moment of the strike scales each contact's
stiffness between 1 and its `una_corda_stiffness_scale`.

### 6.4 Dampers, sleeping, output

- Damper: `σₙ(t) = decay + (1 − lift(t))·damper_decay`, refreshed every
  `control_interval` steps while the lift changes.
- The strings of a key are awake while their hammer is in contact, their
  damper is lifted, or their energy is above the sleep threshold; they sleep
  and wake together. With `sympathetic_strings = false`, strings that were
  never struck stay asleep.
- A sleeping string still stiffens the bridge with its tension: the
  `(T/L)·γ²` term of `G_p` is kept for every string on the board modes it
  matters for (`sleeping_stiffness_tolerance`). Summed over the instrument
  this stiffness is about 8·10⁵ N/m, comparable to the board's own at its
  lowest mode: the default board's first resonance is 47 Hz as a bare plate
  and about 70 Hz with the strings on. Without the term that resonance would
  jump whenever the pedal woke the strings.
- Keybed impacts enter the board at `keybed_shape` as a half-sine force pulse
  of length `thump.pulse_s` whose time integral is the impulse.
- The render runs to `ActionOutput::end_time + tail_s`, and stops earlier once
  the output has stayed below `tail_threshold_db` relative to its peak for
  `tail_window_s`.

Cost on one core at the default 2× oversampling, for the default model (472
string polarizations, 18,000 string modes, 504 board modes): about 0.13 s per
second of sound with two keys held and 1.2 to 1.5 s with the pedal down and
every string awake. The inner loops use AVX2 or AVX-512 when the CPU has them
and are about four times slower without.

## 7. Room

The room is a box with a material per surface. A material has an absorption
coefficient `α` and a scattering coefficient `s` in eight octave bands from
62.5 Hz to 8 kHz. Sources are placed with the piano (`[room.piano]`), and each
microphone has a position, a pointing direction and a first-order pattern.

The impulse response from a source to a microphone has two parts:

- **Early, image sources** up to `image_source_order`. A path of length `r`
  contributes a band-limited pulse at `r/c` of height
  `(1/r) · Π √((1−α)(1−s)) · air(r) · microphone pattern`, per band.
- **Late, ray tracing.** `ray_count` rays per source position carry energy per
  band (bands share rays only where every surface has the same scattering
  coefficient in them; otherwise each group of bands gets its own rays). At
  each surface the energy is multiplied by `1 − α`; the ray is scattered
  (Lambert) with probability `s`, otherwise mirrored. Energy reaches a
  microphone in two ways: at every diffuse bounce a share is sent straight to
  it (`e·(1−α)·s·cos θ/(π·d²)`), and rays whose last bounce was a mirror are
  caught by a sphere of radius `receiver_radius_m` around it (`e·ℓ/V` for a
  chord of length `ℓ` in a sphere of volume `V`). Each of N rays starts with
  `4π/N`, which makes a free path of length `r` deliver `1/r²`. The energy is
  collected into a histogram over time and band, smoothed over
  `tail_smoothing` of the elapsed time. Paths already covered by the image
  sources (purely specular, order up to `image_source_order`) are left out.
  The histogram shapes a noise sequence into the reverberant tail.

The two parts use the same units, so that a free-field path of length `r` is a
pulse of height `1/r`. Air absorption follows ISO 9613-1 per band and can be
switched off with `air_absorption`.

Directional sources: sources that share a panel share a position. A path that
leaves a panel in direction `d` is assigned to the source of that panel whose
direction is closest to `d`.

`[[room.panels]]` adds rectangular reflectors (the piano lid) that the ray
tracer sees; the image-source method only sees the six walls.

`mode = "image_source"` drops the late part; `mode = "free_field"` keeps only
the direct path.

The pressure at each microphone is the sum over sources of the source signal
convolved with its impulse response.

## 8. Output

`Sound { sample_rate, channels }`, one channel per microphone, with
`to_wav`, `to_wav_with(format)`, `to_wav_bytes` and `from_wav`.

Physical pressure is mapped to sample values by `[render]`: `normalize =
"peak"` scales each render to `peak_dbfs`; `normalize = "none"` divides by
`pascals_full_scale`, which keeps loudness differences between renders.

## 9. Configuration

One TOML file, every field optional:

| Section | Contents |
|---|---|
| `[render]` | sample rate, tail, output level |
| `[air]` | temperature, humidity, pressure |
| `[touch]` | MIDI velocity to hammer speed, force profile, pedal forces |
| `[piano.action]`, `[piano.pedals]` | regulation figures of the mechanism |
| `[piano.strings]` | scale, losses, partial limits, polarization |
| `[piano.hammers]` | mass, felt stiffness and exponent, strike point |
| `[piano.dampers]` | extent and resistance |
| `[piano.tuning]` | pitch and stretch rule |
| `[piano.soundboard]` | plate, ribs, bridge line |
| `[piano.radiation]` | panels and directions |
| `[solver]` | oversampling, sleeping, sympathetic strings |
| `[room]` | size, materials, piano placement, microphones, ray settings |

Per-key quantities are curves: `{ interp = "log", points = [[21, 2.01], [108, 0.051]] }`.
`st-render --print-default-config` prints every value.

## 10. Evaluation

The harness walks a dataset of MIDI and audio pairs (the MAESTRO layout with
its CSV index, or any directory of same-named `.mid`/`.wav` files), renders an
excerpt of each MIDI file with every `Renderer`, aligns the result to the
recording and scores it.

Before scoring, both sounds are brought to one sample rate and to mono (and
optionally kept per channel), the time offset is estimated by cross-correlating
onset envelopes (third-octave bands from 1 kHz up, where attacks are sharpest)
within a search window, and the gain is matched.

Waveform errors between a model and a recording of a different piano are
dominated by phase, so the metrics are grouped by what they can tell:

| Group | Metrics | What it shows |
|---|---|---|
| Waveform | MSE, mean absolute error, SI-SDR | Listed for completeness. Near chance for any synthesis that is not sample-accurate. |
| Spectrum | log-spectral distance, spectral convergence, multi-resolution STFT distance, log-mel distance, mel-cepstral distortion | Overall timbre and its change over time. |
| Bands | long-term level difference per third-octave band; per-band envelope error over time | Which frequency ranges are too loud, too quiet or decay wrongly. |
| Dynamics | RMS envelope correlation and error, onset-strength correlation | Whether loudness follows the playing. |
| Pitch content | chroma (semitone-band) similarity | Sanity check that the right notes sound at the right times. |
| Notes (uses the MIDI) | per note: tuning deviation in cents, inharmonicity coefficient, partial level profile and its tilt, partial decay rates, attack time, level and brightness against velocity, share of expected partials found | Errors that map onto physical parameters: tuning and stretch, string stiffness, hammer felt, losses. |
| Release | decay rate and level drop in the silences of the MIDI, when every damper is down | Room reverberation and damper behaviour. |
| Stereo | correlation between the channels, side-to-mid ratio | What the mono metrics cannot see: source width and microphone setup. |

The note-level metrics measure partials at the frequencies the MIDI predicts,
and only use partials that no other sounding note shares (including notes held
by the pedal) and that stand clear of the noise. They are reported per
register. In dense pedalled music only a few percent of partials qualify, so
sparse pieces say more per second; the velocity slopes in particular need far
more than a minute of music to be trusted.

Baselines put the numbers on a scale: silence, and a naive additive synthesizer
(harmonic partials with exponential decay).

## 11. Accuracy

What emerges from the model without being programmed in: stretched partials,
brighter tone at higher dynamics, the comb in the spectrum from the strike
point, two-stage decay and beating within a note, sympathetic resonance with
the pedal down, reverberation time and early reflections of the room.

Known approximations, roughly in order of audible weight:

| Part | Approximation | More accurate alternative |
|---|---|---|
| Parameters | Literature-order defaults, not a measured piano | Calibrate against measurements or the evaluation harness |
| Soundboard | Rectangular, simply supported, ribs smeared | Finite-element modes of the real outline with ribs and bridges |
| Strings | Linear; no longitudinal waves or phantom partials | Geometrically exact nonlinear string |
| Losses | Fitted `σ₀ + σ₁ω²` | Derived from air, viscoelastic and thermoelastic terms |
| Damper | Diagonal modal damping | A localized element that couples modes |
| Radiation | Far field of a baffled plate, phase at each mode's frequency, coarse directions | Boundary-element solve around case and lid |
| Room | Geometric acoustics, box plus panels | Wave solver below the Schroeder frequency; diffraction |
| Room panels | Seen by rays only: early sound passes through the lid and its reflection arrives as shaped noise | First-order image sources of panels with a visibility test |
| Reverberant tail | Independent noise per source and microphone, so the tails of two microphones are uncorrelated even in the bass | Shared noise with frequency-dependent coherence |
| Action | Two bodies, simple repetition. The key needs 84 ms to rise, so dampers of notes under 90 ms land late; the hammer's rebound onto the key, which speeds a real key up, is missing | Multibody action with escapement, repetition lever and hammer rebound |
| Fast repeats | A same-key repeat faster than the action allows (about 14 Hz at mezzo forte) strikes late: 16 of 8,763 notes in three MAESTRO pieces, by up to 76 ms | As above |
| Noise | Keybed thump only | Damper, pedal and hammer-shank noise |
| Horizontal polarization | Scalar coupling to the board's normal motion | Bridge motion in all directions |
| Bridge | A lever factor on the plate's mobility | The bridge as a beam in the soundboard's modes |
| Strung board | The strings' tension stiffness raises the first board resonance from 47 Hz to about 70 Hz, above the 50 Hz or so measured on strung pianos; the plate has not been retuned for it | Calibrate the plate with the strings on |

Cheaper settings: `strings.horizontal_polarization = false`, lower
`max_frequency_hz`, `solver.oversampling = 1`, `solver.sympathetic_strings =
false`, `room.mode = "image_source"`. `examples/fast.toml` uses the first
three and renders pedalled music about three times faster than real time on
one core, against about real time for the defaults.

## 12. First measurements

Default configuration against four MAESTRO recordings (the first 20 s of the
four shortest pieces; means), 2026-11-29. The baselines are silence and a
naive additive synthesizer.

| Metric | Silence | Additive | This model |
|---|---:|---:|---:|
| Mean squared error (FS²) | 0.0068 | 0.013 | 0.013 |
| Log-spectral distance (dB) | 9.85 | 6.57 | 4.30 |
| Log-mel distance (dB) | 26.0 | 11.7 | 7.44 |
| Mel-cepstral distortion (dB) | 7.94 | 4.65 | 2.55 |
| Third-octave band level difference (dB) | 75.1 | 7.2 | 6.6 |
| Band envelope error over time (dB) | 31.0 | 13.9 | 8.3 |
| RMS envelope correlation | 0 | 0.865 | 0.896 |
| Chroma similarity | 0 | 0.907 | 0.884 |
| Share of the recording's partials found | 0 | 0.90 | 0.70 |
| Absolute tuning error (cents) | n/a | 3.1 | 4.3 |

What the note-level and band metrics say about the model:

- Inharmonicity is 0.84 of the recordings' on average, without fitting.
- Partials decay 1.4 times too fast overall, and about twice too fast between
  C3 and B3.
- The bass is too dull: 31 to 41 % of the recordings' partials below C3 are
  found in the render, against 78 to 93 % between C4 and B5.
- Above 5 kHz the render is 12 to 14 dB too quiet, and below 40 Hz 7 to 23 dB.
- The reverberation in the silences decays at 1.2 times the recordings' rate.
- The two channels are more alike than in the recordings (correlation 0.58
  against 0.40).

Four excerpts are too few to tune parameters finely; the two soundboard
defaults above are the only ones set from them.
