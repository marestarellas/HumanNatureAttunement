# Natural rhythms and audiovisual tagging (evidence brief)

Scope. Grounding for Core-8 experiments with the g.tec Unicorn (8 channels, 250 Hz, mastoid reference) on brain coupling to natural visual and auditory rhythms. Compiled 2026-12-13 from about 20 web searches and fetches.

Verification key
- **[V-full]** full text or abstract opened and read.
- **[V-rec]** bibliographic record and abstract-level claims confirmed through search results (publisher, PubMed, institutional repository), full text unopened.
- **[unverified]** cited from prior knowledge or a secondary mention. Check before citing in a paper.

---

## Q1. Physics of natural rhythms a viewer or listener perceives

### Takeaway
Fire is the one natural source with a robust narrowband peak. Its puffing frequency follows f ≈ 1.5–1.7 / sqrt(D) Hz (about 1.5–3 Hz for a campfire, about 10 Hz for a candle bundle). Trees sway at a damped fundamental (about 0.1–1 Hz) under broadband wind forcing. Surf is quasi-periodic at 0.05–0.15 Hz with strong cycle-to-cycle jitter. Water, rain and the temporal spectrum of natural movies are scale-free (1/f-like), and so are the loudness fluctuations of most natural sounds.

### Cited findings
1. **Flame puffing law.** Puffing frequency of buoyant diffusion flames and pool fires scales as D^-1/2, with a prefactor near 1.5 reported by Trefethen and Panton and by Cetegen and Ahmed. The equivalent form is St ≈ 0.56 Fr^-0.5 for pool fires (0.29 for jet flames). Source: Xia & Zhang (2018), "Flickering of buoyant diffusion flames: a vortex dynamics revisit", arXiv:1803.10400, https://arxiv.org/abs/1803.10400 [V-rec].
2. Cetegen, B. M. & Ahmed, T. A. (1993). Experiments on the periodic instability of buoyant plumes and pool fires. *Combustion and Flame* 93, 157–184. https://doi.org/10.1016/0010-2180(93)90090-P [V-rec for the D^-1/2 derivation via citing review, DOI unverified].
3. Malalasekera, W. M. G., Versteeg, H. K. & Gilchrist, K. (1996). A review of research and an experimental study on the pulsation of buoyant diffusion flames and pool fires. *Fire and Materials* 20, 261–271. Best fit f = 1.68 D^-0.5 over a wide data range, and frequency is nearly independent of fuel flow rate for fixed D. https://repository.lboro.ac.uk/articles/journal_contribution/A_review_of_research_and_experimental_study_on_the_pulsation_of_buoyant_diffusion_flames_and_pool_fires/9547682 [V-rec].
4. Hamins, A., Yang, J. C. & Kashiwagi, T. (1992). An experimental investigation of the pulsation frequency of flames. *Proc. Combustion Institute* 24, 1695–1702. Shows the D^-1/2 law is equivalent to a Strouhal–Froude correlation [unverified, mentioned in record 1].
5. **Worked values** from f = 1.5 / sqrt(D) [derived here]. D = 0.1 m gives 4.7 Hz, D = 0.3 m (small campfire) 2.7 Hz, D = 0.5 m 2.1 Hz, D = 1 m 1.5 Hz. Larger fires become turbulent and the peak broadens on top of broadband flicker [broadening statement unverified].
6. **Candles.** A single candle burns steadily. A bundle of three or more candles oscillates at about 10 Hz, and two bundles synchronise in-phase or anti-phase. Kitahata, H. et al. (2009). Oscillation and synchronization in the combustion of candles. *J. Phys. Chem. A* 113, 8164–8168. https://doi.org/10.1021/jp901487e [V-rec via citing papers, 10 Hz figure from a 2021 arXiv paper by the same group].
7. Chen, T. et al. (2019). Frequency and phase characteristics of candle flame oscillation. *Scientific Reports*. Oscillation frequency decreases as the number of candles increases. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6344522/ [V-rec, author list unverified]. The commonly quoted 10–15 Hz candle flicker matches f = 1.5 / sqrt(0.01 m) = 15 Hz as an extrapolation [unverified].
8. **Trees.** Field sway frequencies of conifers follow a cantilever-beam model. Broadleaf frequencies depend on branching architecture. Leaves lower both the fundamental frequency and the damping ratio. An FE sycamore model gives f0 = 0.26 Hz. Jackson, T. et al. (2019). An architectural understanding of natural sway frequencies in trees. *J. R. Soc. Interface* 16, 20190116. https://doi.org/10.1098/rsif.2019.0116 (PMC6597771) [V-rec].
9. de Langre, E. (2008). Effects of wind on plants. *Annu. Rev. Fluid Mech.* 40, 141–168. https://doi.org/10.1146/annurev.fluid.40.111406.102135. Review of tree, branch, leaf and crop dynamics. Branches and leaves move at higher frequencies than trunks [unverified].
10. Py, C., de Langre, E. & Moulia, B. (2006). A frequency lock-in mechanism in the interaction between wind and crop canopies. *J. Fluid Mech.* 568, 425–449. Crop waves ("honami") lock to the canopy natural frequency, around 1 Hz [unverified].
11. **Surf.** Breaking waves dominate surf-zone ambient noise. Local breakers appear as discrete broadband events in the spectrum. Ringing bubbles dominate underwater surf noise from 500 Hz to 50 kHz, and noise level scales roughly with the square of RMS wave height. Deane, G. B. "Bubbles and the sound of breaking surf", *Proc. Institute of Acoustics*. https://www.ioa.org.uk/system/files/proceedings/gb_deane_bubbles_and_the_sound_of_breaking_surf.pdf [V-rec]. A pressure record in heavy Monterey Bay surf peaked at 8–10 s wave period (surf-zone ambient noise report, DTIC/NPS) [V-rec, exact report unverified].
12. Standard wave climate. Wind sea has periods of about 2–10 s and swell about 10–20 s. Wave groups produce "surf beat" at infragravity periods of about 25–250 s. Munk, W. H. (1949). Surf beats. *Trans. AGU* 30, 849–854. https://doi.org/10.1029/TR030i006p00849 [unverified]. The perceived surf envelope is therefore a quasi-periodic train of noise bursts at 0.05–0.15 Hz with group modulation at 0.005–0.04 Hz [derived here].
13. **Water sounds.** Running-water recordings are scale-invariant across the full spectro-temporal range. A synthetic sound reads as natural and water-like only when scale-invariant statistics are imposed, and only for a limited range of the Q parameter. Geffen, M. N., Gervain, J., Werker, J. F. & Magnasco, M. O. (2011). Auditory perception of self-similarity in water sounds. *Front. Integr. Neurosci.* 5, 15. https://doi.org/10.3389/fnint.2011.00015 [V-rec].
14. McDermott, J. H. & Simoncelli, E. P. (2011). Sound texture perception via statistics of the auditory periphery. *Neuron* 71, 926–940. https://doi.org/10.1016/j.neuron.2011.06.032. Rain, streams, fire crackle and wind are recognisable from time-averaged envelope and modulation-band statistics alone [unverified].
15. Voss, R. F. & Clarke, J. (1975). '1/f noise' in music and speech. *Nature* 258, 317–318. https://doi.org/10.1038/258317a0. Loudness and pitch fluctuations of music and speech have 1/f spectra below about 1 Hz [unverified].
16. Ding, N. et al. (2017). Temporal modulations in speech and music. *Neurosci. Biobehav. Rev.* 81, 181–187. https://doi.org/10.1016/j.neubiorev.2017.02.011. Modulation spectra of 25 h of speech (9 languages) and 39 h of Western music peak broadly near 5 Hz and 2 Hz respectively. Music carries more energy than speech below 4 Hz [V-rec].
17. **Natural movies.** Spatiotemporal power spectrum of more than 1000 motion-picture segments. The temporal part follows a power law of about ω^-2 at fixed spatial frequency, and the joint spectrum is non-separable, explained by the distribution of object velocities. Dong, D. W. & Atick, J. J. (1995). Statistics of natural time-varying images. *Network* 6, 345–358. https://doi.org/10.1088/0954-898X/6/3/003 [V-rec].
18. Billock, V. A., de Guzman, G. C. & Kelso, J. A. S. (2001). Fractal time and 1/f spectra in dynamic images and human vision. *Physica D* 148, 136–146. https://doi.org/10.1016/S0167-2789(00)00174-3. Temporal spectra of natural video are 1/f^β with β around 1–2 [unverified].
19. **Neural tuning to 1/f dynamics.** Ferret A1 neurons fire more and respond more reproducibly to tone sequences whose pitch and loudness random walks have 1/f^γ spectra with γ between 1 and 1.5. Garcia-Lazaro, J. A., Ahmed, B. & Schnupp, J. W. H. (2006). Tuning to natural stimulus dynamics in primary auditory cortex. *Current Biology* 16, 264–271. https://doi.org/10.1016/j.cub.2005.12.013 [V-rec]. The tuning emerges at forebrain stages of the ascending pathway. Garcia-Lazaro, Ahmed & Schnupp (2011). *PLoS ONE* 6, e22584. https://doi.org/10.1371/journal.pone.0022584 [V-rec].

### Gaps
- No measured luminance-flicker spectrum of a filmed campfire or fireplace as seen on screen. The project's own 24 filmed clips can fill this directly.
- No perceptual study of surf envelope periodicity (period jitter, attack/decay shape) and none of rain envelope spectra beyond texture statistics.
- Leaf flutter and grass frequencies are known mainly from fluid-mechanics reviews, with few direct video measurements.

---

## Q2. Auditory frequency tagging

### Takeaway
The 40 Hz ASSR is the largest and most detectable steady-state response in awake adults, with fronto-central maxima (Fz/Cz against mastoid, which matches the Unicorn montage). Rates of 2–20 Hz evoke cortical responses that overlap with ERPs, alpha and delta, so SNR at the tag is lower and more variable. Natural sounds carry their own AM (speech ~5 Hz, music ~2 Hz) and cortex tracks envelopes of non-speech sounds, though tracking of environmental sounds is weaker than for speech and less studied.

### Cited findings
1. Picton, T. W., John, M. S., Dimitrijevic, A. & Purcell, D. (2003). Human auditory steady-state responses. *Int. J. Audiol.* 42, 177–219. https://doi.org/10.3109/14992020309101316. Standard review of ASSR rates, sources, F-test detection and recording time [unverified].
2. Search-level synthesis of the ASSR methods literature. Amplitudes peak near 40 Hz in awake adults, responses remain detectable at about 20 and 80 Hz, cortical generators dominate below about 40 Hz and brainstem generators above about 80–100 Hz. One MEG study reports response power decreasing with rate below 20 Hz, others report an increase from 10 to 40 Hz [V-rec, individual studies unverified]. A mutual-information stopping-rule study needed about 1500 sweeps in some conditions. https://acnl.sitehost.iu.edu/pdfs/ija2016.pdf [V-rec].
3. Ross, B., Borgmann, C., Draganova, R., Roberts, L. E. & Pantev, C. (2000). A high-precision magnetoencephalographic study of human auditory steady-state responses to amplitude-modulated tones. *JASA* 108, 679–691. https://doi.org/10.1121/1.429600 [unverified].
4. **Practical note for the Unicorn [derived here].** At 250 Hz sampling the Nyquist limit is 125 Hz, so 80 Hz ASSRs are recordable in principle but small. With a continuous tag and FFT over T seconds, bin width is 1/T, so noise power per bin falls and SNR rises roughly in proportion to T for a phase-stable response.
5. **Natural AM.** Ding et al. (2017), see Q1 item 16 [V-rec].
6. **Envelope tracking of non-speech sounds.** EEG TRFs to amplitude-modulated noise whose modulation spectra match speech and other natural sounds show distinct neural dynamics for each modulation spectrum. Teng, X., Meng, Q. & Poeppel, D. (2021). Modulation spectra capture EEG responses to speech signals and drive distinct temporal response functions. *eNeuro* 8. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7810259/ [V-rec, DOI unverified].
7. Letting the TRF vary with stimulus intensity improves EEG prediction for both AM noise and speech. Drennan, D. P. & Lalor, E. C. (2019). Cortical tracking of complex sound envelopes: modeling the changes in response with intensity. *eNeuro* 6. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6597859/ [V-rec, DOI unverified].
8. Time-locking to the amplitude envelope stood out for spoken words and was weak for environmental sounds with matched meaning and similar modulation (MEG, decoding). "Dynamic time-locking mechanism in the cortical representation of spoken words", *eNeuro* (2020). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7470935/ [V-rec, author list unverified].

### Gaps
- No ASSR or envelope-TRF study with natural soundscapes (surf, rain, fire crackle) as carriers was found.
- No published ASSR SNR or minimum recording time for the Unicorn. A short pilot (40 Hz AM noise, 3–5 min, Fz/Cz) would establish this for the rig.

---

## Q3. Audio-visual frequency tagging

### Takeaway
SSVEP and ASSR can be recorded simultaneously and each is boosted by attending its modality. Cross-modal intermodulation (fV ± fA) is the weakest link in the literature. Two careful studies (MEG and EEG) found none, and the clearest positive report used high-frequency invisible tagging of meaningful speech and gesture. Audiovisual synchrony at a shared low rate enhances the shared-rate response. No study found directly compares simple ratios (1:2, 2:3) with unrelated frequencies across modalities.

### Cited findings
1. Giani, A. S., Ortiz, E., Belardinelli, P., Kleiner, M., Preissl, H. & Noppeney, U. (2012). Steady-state responses in MEG demonstrate information integration within but not across the auditory and visual senses. *NeuroImage* 60, 1478–1489. https://research.birmingham.ac.uk/en/publications/steady-state-responses-in-meg-demonstrate-information-integration/ Intermodulation appeared within vision (two visual tags) and was absent across modalities, also under modality-specific attention [V-rec, DOI 10.1016/j.neuroimage.2012.01.114 unverified].
2. Regan, M. P., He, P. & Regan, D. (1995). An audio-visual convergence area in the human brain. *Exp. Brain Res.* 106, 485–487. https://doi.org/10.1007/BF00231071. Early report of AV intermodulation in MEG [unverified].
3. Nozaradan, S., Peretz, I. & Mouraux, A. (2012). Steady-state evoked potentials as an index of multisensory temporal binding. *NeuroImage* 60, 21–28. https://doi.org/10.1016/j.neuroimage.2011.11.065. Low-rate AV streams at congruent vs incongruent rates [V-rec as cited by later AV tagging papers, design details unverified].
4. Covic, A., Keitel, C., Porcu, E., Schröger, E. & Müller, M. M. (2017). Audio-visual synchrony and spatial attention enhance processing of dynamic visual stimulation independently and in parallel. *NeuroImage* 161, 32–42. https://doi.org/10.1016/j.neuroimage.2017.08.022. Gabors flickered at 14.17 and 17 Hz and pulsed at 3.14 and 3.63 Hz, with a tone frequency-modulated at one pulse rate. Synchrony amplified only the pulse-rate response, and spatial attention acted as a gain on flicker and pulse responses, independently of synchrony [V-rec, intermodulation analysis not confirmed].
5. Lapenta, O. M., Keller, P. E., Nozaradan, S. & Varlet, M. (2023). Spatial and temporal (non)binding of audiovisual rhythms in sensorimotor synchronisation. *Exp. Brain Res.* 241, 875–887. https://doi.org/10.1007/s00221-023-06569-x. Visual dot at 15 Hz and an auditory tag (fV ± fA reported as 17 and 47 Hz, implying 32 Hz) both gave significant responses, and fV ± fA intermodulation was absent. Congruency did not change EEG or synchronisation [V-rec].
6. Drijvers, L., Jensen, O. & Spaak, E. (2021). Rapid invisible frequency tagging reveals nonlinear integration of auditory and visual information. *Human Brain Mapping* 42, 1138–1152. https://doi.org/10.1002/hbm.25282 (preprint https://www.biorxiv.org/content/10.1101/2020.04.29.067454). Speech tagged at 61 Hz and gesture at 68 Hz gave an intermodulation peak at 7 Hz in MEG [V-rec for the finding, DOI and pages unverified].
7. **Crossmodal attention.** 40 Hz AM tones with a 7.5 Hz letter flicker. Attending audition enhanced the ASSR (right superior temporal gyrus), attending vision enhanced mainly the SSVEP second harmonic (inferior occipital and lateral occipitotemporal). Saupe, K., Schröger, E., Andersen, S. K. & Müller, M. M. (2009). Neural mechanisms of intermodal sustained selective attention with concurrently presented auditory and visual stimuli. *Front. Hum. Neurosci.* 3, 58. https://doi.org/10.3389/neuro.09.058.2009 [V-rec].
8. First EEG demonstration that intermodal attention enhances the 40 Hz ASSR. Saupe, K., Widmann, A., Bendixen, A., Müller, M. M. & Schröger, E. (2009). *Psychophysiology* 46, 321–327. https://doi.org/10.1111/j.1469-8986.2008.00765.x [V-rec, DOI unverified].
9. Speech babble with a 40 Hz ASSR and letter streams with a 4.3 Hz visual steady-state response. Each response was larger when its modality was attended. Keitel, C., Schröger, E., Saupe, K. & Müller, M. M. (2011). *Exp. Brain Res.* 213, 321–327 [V-rec for the finding, citation details unverified].
10. Keitel, C., Maess, B., Schröger, E. & Müller, M. M. (2013). Early visual and auditory processing rely on modality-specific attentional resources. *NeuroImage* 70, 240–249. https://doi.org/10.1016/j.neuroimage.2012.12.046 [unverified].

### Gaps
- No direct test of 1:1, 1:2 or 2:3 AV ratios against unrelated frequencies. Integer ratios make harmonics of one tag coincide with harmonics or intermodulation terms of the other (for example 4 and 6 Hz share 12 Hz), so they confound integration with harmonic overlap. Incommensurate pairs keep fV ± fA uniquely identifiable [derived here].
- Cross-modal intermodulation in EEG is unreliable at low and mid rates. Treat it as exploratory and power the design on the tagged frequencies themselves.

---

## Q4. 1/f (spectral exponent) tracking for natural stimuli

### Takeaway
Waschke et al. (2021) show that the EEG spectral exponent over auditory and visual cortex tracks the spectral exponent of synthetic stimuli in the attended modality, while evoked responses stay unchanged, and that tracking strength predicts behaviour. No study found tests this with natural sounds or videos, and none compares exponent tracking with oscillatory or envelope tracking for chaotic stimuli such as fire or surf. Exponent measures are confounded by evoked broadband power, so stimulus-locked transients must be handled.

### Cited findings
1. Waschke, L., Donoghue, T., Fiedler, L., Smith, S., Garrett, D. D., Voytek, B. & Obleser, J. (2021). Modality-specific tracking of attention and sensory statistics in the human electrophysiological spectral exponent. *eLife* 10, e70068. https://doi.org/10.7554/eLife.70068. The EEG exponent is sensitive to anaesthesia-driven and attention-driven E:I changes. Exponents over auditory and visual sensory cortices tracked stimulus exponents of the corresponding attended modality, evoked responses remained unchanged, and coupling strength correlated positively with performance [V-rec, full-text fetch blocked, stimulus parameters unverified]. A peer reviewer proposed that the effect could reflect attention-driven temporal tracking of the stimulus waveform. https://elifesciences.org/articles/70068/peer-reviews [V-rec].
2. Music listening lowers the scaling exponent of cortical activity, and in temporal areas this change relates to listening pleasure (authors propose brain–music 1/f resonance). https://pmc.ncbi.nlm.nih.gov/articles/PMC6881362 [V-rec, likely Borges et al. 2019 *Sci. Rep.* 9, 17700, authors unverified].
3. A review of scale-free brain activity reports that natural soundscapes, speech and music have 1/f loudness and pitch fluctuations, that scale-free stimuli modulate scale-free neural dynamics, and that baseline scale-free dynamics predict processing of such stimuli. https://pmc.ncbi.nlm.nih.gov/articles/PMC5075946 [V-rec, authors and venue unverified].
4. Event-related broadband changes confound the EEG aperiodic exponent, and removing ERPs changes the estimate. https://eprints.gla.ac.uk/282473/1/282473.pdf [V-rec, likely Gyurkovics, Clements, Low, Fabiani & Gratton (2022) *J. Neurosci.*, unverified].
5. **Complexity matching.** Information transfer between complex systems is maximal when their 1/f exponents match. West, B. J., Geneston, E. L. & Grigolini, P. (2008). Maximizing information exchange between complex networks. *Physics Reports* 468, 1–99. https://doi.org/10.1016/j.physrep.2008.06.003 [unverified]. Behavioural support from conversation. Abney, D. H., Paxton, A., Dale, R. & Kello, C. T. (2014). Complexity matching in dyadic conversation. *J. Exp. Psychol. Gen.* 143, 2304–2315 [unverified].
6. Garcia-Lazaro et al. (2006, 2011), see Q1 item 19. Single-unit evidence that auditory cortex prefers 1/f^γ dynamics with γ ≈ 1–1.5 [V-rec].

### Gaps
- No published test of exponent tracking with natural stimuli. Fire, surf, rain and stream clips span a range of temporal exponents and can serve as the natural arm of a Waschke replication.
- No head-to-head comparison of exponent tracking vs envelope TRF vs steady-state tagging on the same chaotic stimuli. A design that computes all three on the same recordings answers this directly.
- Exponent estimation needs a fitting range clear of the tag frequencies, line noise and their harmonics, or the tags must be notched out before fitting [derived here].

---

## Q5. Practical session lengths and trial counts with consumer EEG

### Takeaway
The Unicorn gives valid spectral measures even with dry electrodes, while ERP quality needs saline or gel. Steady-state designs suit it well because they rely on spectra. SSVEPs at 6–20 Hz are detectable in seconds, ASSRs need minutes, and envelope TRFs need on the order of 10 min per condition. Wet or saline electrodes over Oz/PO7/PO8 and Fz/Cz are advisable for ASSR and TRF work.

### Cited findings
1. Pontifex, M. B. & Coffman, C. A. (2023). Validation of the g.tec Unicorn Hybrid Black wireless EEG system. *Psychophysiology* e14320. https://doi.org/10.1111/psyp.14320. Recorded concurrently with a lab-grade low-impedance system. Spectral data were valid with no conductive solution, ERPs required a conductive (saline) solution. 8 channels, 24-bit, 250 Hz, mastoid reference [V-full abstract].
2. Zhu, F. et al. (2021). An open dataset for wearable SSVEP-based brain-computer interfaces. *Sensors* 21, 1256. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7916479/. Dry electrodes give lower signal quality and user experience than wet electrodes for SSVEP [V-rec, author list unverified].
3. SSVEP BCIs routinely classify targets from 1–4 s windows with 8 channels (for example 93.2% accuracy, 12 targets, claw-shaped dry electrodes) [V-rec via search snippet, source paper unverified].
4. Crosse, M. J. et al. (2021). Linear modeling of neurophysiological responses to speech and other continuous stimuli. *Front. Neurosci.* 15, 705621. https://doi.org/10.3389/fnins.2021.705621. Methodological guidance on TRF data length and regularisation, with about 10–20 min of stimulus per condition as a common target [unverified].
5. ASSR detection in individuals uses F-tests over sweeps, and required sweeps range from a few hundred to about 1500 depending on rate and stopping rule (Q2 item 2) [V-rec].
6. Waschke et al. (2021) trial counts and stimulus durations could not be retrieved (eLife and bioRxiv blocked automated fetch) [unverified].

### Gaps
- No published ASSR, envelope-TRF or spectral-exponent study on the Unicorn itself. The rig's own SNR per minute at 40 Hz and at the visual tags should be measured in a rehearsal before fixing block lengths.
- Consumer-EEG TRF data lengths for non-speech sounds are unreported.

---

## Search log (budget about 20)
Flame puffing law, candle oscillation, Waschke eLife (search plus two blocked fetches, one blocked bioRxiv fetch), Giani 2012, Covic 2017, AV intermodulation 2023, ASSR rates and sweeps, Geffen 2011, Dong & Atick 1995, tree sway, surf noise, Garcia-Lazaro 2006, intermodal attention ASSR/SSVEP, aperiodic exponent with natural stimuli, Unicorn SSVEP validation, Pontifex PDF, Ding 2017, envelope TRF for environmental sounds.
