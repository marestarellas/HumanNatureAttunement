# Recording a frequency-tagging session with the Unicorn BCI Core-8

This page describes the recording chain for SSVEP and frequency-tagging tests
with a g.tec Unicorn BCI Core-8, `gteclsl`, PsychoPy and LSL, and the timing
accuracy each part gives.

## What the device offers for timing

The Core-8 streams 8 EEG channels at 250 Hz over Bluetooth Low Energy, in
packets of 4 samples, 62.5 packets per second. Each packet carries a 24-bit
packet counter and a status word. The device has no trigger input, no digital
input and no auxiliary channel (`PROTOCOL.md` in `gteclsl`).

`gteclsl` stamps each packet with the LSL clock when it arrives. The stamps
therefore include the radio delay, which changes from packet to packet. The
packet counter is exact, and the sample clock of the device is a crystal.

## The chain

| part | role |
| --- | --- |
| `gteclsl stream --montage unicorn --aux` | EEG stream and packet-counter stream on LSL |
| `scripts/presentation/tagging_session.py` | stimuli in PsychoPy, `HNA_markers` and `HNA_frames` streams |
| `scripts/acquisition/record_lsl.py` or LabRecorder | one file with all four streams |
| `scripts/acquisition/check_sync.py` | timing report and tagged responses |

Everything runs on one computer, so all stamps share one clock.

### Device clock

`HNA.acquisition.sync.rebuild_eeg` gives every sample an index from the packet
counter and fits the line from index to LSL time through the packets that
arrived fastest in each 2 s block. Lost packets become gaps of NaN at the right
place. The slope is the true sample rate of the device in LSL seconds. The
rebuilt times equal the acquisition times plus the fastest radio transfer, a
constant.

### Stimulus clock

Every stimulus value is a function of the frame number. The session script
reads the LSL clock as each flip returns and sends trial number, frame number
and photodiode patch state on `HNA_frames`. `sync.stimulus_time` turns the flip
log into the stimulus phase at any LSL time, dropped frames included.

### The constant that remains

After both fits the EEG and the stimulus sit on one clock, up to one constant,
the fastest radio transfer plus the display lag. A photodiode measures it. The
session script draws a patch in the bottom-left corner (`--photodiode`) that
follows a pseudo-random on/off sequence. A photodiode taped over the patch and
wired to one EEG input records the light in the EEG file, and
`check_sync.py --photodiode-channel <label>` reports the delay.

## Accuracy

| question | what limits it | accuracy |
| --- | --- | --- |
| amplitude and SNR at the tag | frequency of the device clock against the display | the clock fit gives the device rate to a few parts per million over a session |
| phase from trial to trial | spread of the fastest packets around the clock line, flip stamps | below one sample of 4 ms (0.3 ms in the simulated run) |
| delay from the light to the response | fastest radio transfer plus display lag | unknown constant of tens of ms, measured to about one sample with the photodiode |

In the simulated session the photodiode path returned 24.0 ms for a true
23.0 ms (14 ms display, 9 ms radio). The unit tests recover the sample times,
a lost-packet gap and the phase lag of a 10 Hz response within 1.5 ms.

## Steps

All commands run from a checkout of the toolbox. `PY` stands for the PsychoPy
standalone Python, `"C:\Program Files\PsychoPy\python.exe"`, which ships numpy
and pylsl.

1. Set the stimulus display to a fixed 60 Hz or 120 Hz mode and turn variable
   refresh rate off.
2. Write the protocols.

   ```
   uv run python scripts/acquisition/make_tagging_protocol.py sync_check protocols/sync_check.json --refresh 60
   uv run python scripts/acquisition/make_tagging_protocol.py first_test protocols/first_test.json --refresh 60
   ```
3. Rehearse without the headset. Start the simulated device, the recorder and
   the session in three terminals, then run the check.

   ```
   PY scripts/acquisition/simulate_unicorn.py --photodiode-channel 0
   PY scripts/acquisition/record_lsl.py data/sim_run.npz
   PY scripts/presentation/tagging_session.py protocols/sync_check.json --fullscreen --photodiode
   uv run python scripts/acquisition/check_sync.py data/sim_run.npz --photodiode-channel Fz
   ```
4. Record with the headset. Replace the simulator with `gteclsl`.

   ```
   gteclsl stream --montage unicorn --aux
   PY scripts/acquisition/record_lsl.py data/sub-test_run-01.npz
   PY scripts/presentation/tagging_session.py protocols/first_test.json --fullscreen
   uv run python scripts/acquisition/check_sync.py data/sub-test_run-01.npz
   ```

The session script shows a start screen once its streams are live. Start the
recorder, then press space. The recorder stops by itself on the `session_end`
marker.

## Reading the report

- `lost samples` counts samples in packets that never arrived.
- `packet delay above the fastest path` describes the radio jitter that the
  clock fit removes.
- `spread of the fastest packets around the clock line` is the precision of
  the rebuilt sample times.
- `drop` counts frames that stayed on screen for more than 1.5 refresh periods.
- `lag ms` is the phase lag at the tag as a time, between 0 and one cycle. It
  holds the response delay, the display lag and the fastest radio transfer.

## Limitations

- The scripts have run with the simulated device only. The first recording
  with the headset on Windows is still to do, and `gteclsl` reports hardware
  tests on Linux only.
- The live rehearsal ran in a window on a 480 Hz laptop panel, where the flips
  were unlocked from the refresh and 8% of frames ran long. The phase lag
  matched the simulated delay within 0.6 ms in the steadier of two trials. A
  rehearsal on a locked 60 Hz or 120 Hz display is still to do.
- The `.xdf` reader is written for pyxdf and has yet to read a LabRecorder file.
- The photodiode wiring to a Core-8 electrode input is untested. The input
  range is ±150 mV, so a photodiode needs a load resistor that keeps its
  output inside that range.
- The fastest radio transfer can change when the Bluetooth link is set up
  again. A photodiode run in each session covers that.
- Flicker between about 3 and 60 Hz can trigger seizures in people with
  photosensitive epilepsy. Screen participants before presenting these stimuli.
