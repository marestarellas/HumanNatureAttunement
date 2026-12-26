# Neural tracking of natural stimulus dynamics, slow-rhythm entrainment and 1/f stimulus tracking

Scope note for the report writer. Items marked "(retrieved)" had their content read or summarised from the source in this session. Items marked "(citation only)" are well-known references whose existence and DOI are standard, but whose full text was not opened in this session. Treat their numbers as unverified.

## Q1. Waschke et al. 2021 (eLife) and replications or extensions

### Takeaway
Waschke et al. showed in N = 24 that the single-trial EEG aperiodic exponent (fit 3–55 Hz) tracks the spectral exponent of a 1/f-modulated noise stimulus, separately for audition (central electrodes) and vision (occipital electrodes), with moderate-to-large effect sizes. As of December 2026 I found no independent, peer-reviewed replication of the stimulus-exponent tracking effect, and none with naturalistic stimuli.

### Cited Findings
- Reference. Waschke L, Donoghue T, Fiedler L, Smith S, Garrett DD, Voytek B, Obleser J (2021). Modality-specific tracking of attention and sensory statistics in the human electrophysiological spectral exponent. eLife 10, e70068. DOI 10.7554/eLife.70068. Preprint bioRxiv 10.1101/2021.01.13.426522 ([Europe PMC full text, retrieved](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML); [bioRxiv](https://www.biorxiv.org/content/10.1101/2021.01.13.426522.full.pdf))
- Two datasets. (1) A re-analysed anaesthesia EEG dataset (Sarasso et al. 2015), 10 participants, 5 propofol and 5 ketamine, 60 channels. The methods text also says "four per anaesthesia condition", an internal inconsistency. (2) A new attention experiment, 25 recruited, 1 excluded for below-chance performance, N = 24 ([Europe PMC, retrieved](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML))
- Stimulus construction. Four random modulator time series with spectral exponents χ = 0, 1, 2 or 3, made by inverse Fourier transform and low-pass filtered at 100 Hz. Each modulator multiplied a carrier so the long-term carrier spectrum stayed flat. Auditory carrier was white noise (44.1 kHz, high-passed at 200 Hz, RMS-normalised). Visual stimulus was the same modulator down-sampled to 85 Hz and scaled 0.5–1, displayed as the luminance of a disk. Segments were cut from 30 s noise, trials lasted 4–4.5 s. Auditory and visual exponents were uncorrelated within a trial ([Europe PMC, retrieved](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML))
- Stimulus exponents were fit over 1–25 Hz. EEG exponents were fit with FOOOF/specparam v1.0.0 (fixed aperiodic mode) on single-trial spectra (1–100 Hz, 0.5 Hz resolution) from 600 ms after noise onset to target onset, fit range 3–55 Hz. Trials with fit R² < 20% were excluded ([Europe PMC, retrieved](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML))
- Task. 12 blocks × 36 trials (432 trials), attended modality alternated by block. Participants detected brief (400 ms) 6–7.5 Hz sinusoidal amplitude-modulation targets in the attended modality. Modulation depth was staircased to about 70% accuracy ([Europe PMC, retrieved](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML))
- Anaesthesia result. Propofol steepened and ketamine flattened the exponent in every participant (permutation p < 0.0009, five central electrodes) ([Europe PMC, retrieved](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML))
- Attention result. Main effect of attention F(1,92) = 12.98, p = 0.0005, and attention × ROI interaction F(1,92) = 12.91, p = 0.0005. Visual attention flattened occipital spectra relative to auditory attention (t23 = 7.4, p = 1×10⁻⁷, d = 1.52). The central (auditory) effect was smaller (t23 = 2.6, p = 0.01, d = 0.54) ([Europe PMC, retrieved](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML))
- Stimulus tracking. EEG exponents tracked the auditory stimulus exponent at four central electrodes and the visual stimulus exponent at three occipital electrodes (corrected p < 0.02). Across participants, auditory tracking t23 = 5.1, d = 1.03, visual tracking t23 = 3.9, d = 0.79. ERPs did not track stimulus exponents ([Europe PMC, retrieved](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML))
- Attention × tracking. Auditory tracking increased under auditory attention (t23 = 2.4, p = 0.03, d = 0.49). The visual increase under visual attention was non-significant (t23 = 1.0, p = 0.33) ([Europe PMC, retrieved](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML))
- Behaviour. Accuracy 73% visual vs 70% auditory (t23 = 5.8, d = 1.18). A PLS model (latent variable p = 0.03) linked visual tracking with visual accuracy (rho = 0.31) and speed (rho = 0.35), and auditory tracking with auditory speed (rho = 0.30) ([Europe PMC, retrieved](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML))
- Author-stated limitations. Modest N, low power for between-subject PLS, no stimulus-free trials (attention partly confounded with sensory input), unreliable auditory TRFs so the TRF-based account was only a proof of concept, weak central auditory signal on scalp, no resolved mechanism linking stimulus spectrum to EEG spectrum, explicit call for larger replications ([Europe PMC, retrieved](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML))
- A 2026 systematic review of aperiodic EEG and cognition cites the positive correlation between stimulus 1/f features and EEG aperiodic exponent and stresses that aperiodic–cognition associations are context-dependent ([Rev Neurosci 2026, DOI 10.1515/revneuro-2026-0012](https://doi.org/10.1515/revneuro-2026-0012))
- A related, better-replicated effect is stimulus-evoked exponent steepening. A 2026 paper on post-stimulus theta reports that stimulus onset steepened the aperiodic exponent, with modality- and task-specific topographies that survived ERP removal ([PMC13757253](https://pmc.ncbi.nlm.nih.gov/articles/PMC13757253/)). A UCSD undergraduate honours thesis on the ERP CORE open dataset reports post-stimulus steepening from 1.35 to 1.60 after ERP removal (not peer-reviewed) ([Fleury thesis 2025](https://cogsci.ucsd.edu/_files/undergraduates/past-honors-theses/2024-2025/Thesis_Fleury,%20Leo.pdf)). See also [Stimulus-induced changes in 1/f-like background activity in EEG](https://www.researchgate.net/publication/362718447_Stimulus-induced_changes_in_1f-like_background_activity_in_EEG)
- Interpretive caveat on the exponent as an E:I marker. A mouse pharmacology preprint concluded the EEG aperiodic exponent is an unreliable marker of E/I state ([bioRxiv 10.1101/2023.09.21.558828](https://www.biorxiv.org/content/10.1101/2023.09.21.558828.full.pdf))

### Inferences
- The Waschke visual stimulus is a luminance time series with a controlled exponent and a flat long-term carrier, sampled at 85 Hz, analysed over 1–25 Hz. A naturalistic replication would need nature clips whose luminance or motion-energy spectra span a comparable exponent range (about 0–3) while other statistics (mean luminance, contrast, RMS) stay matched. Natural video fluctuations tend to cluster near 1–2, which narrows the usable range compared with the original 0–3 design.
- Waschke's tracking is computed per trial on 4 s segments. With natural clips the per-trial exponent estimate of the stimulus is noisier, so more trials or longer segments will be needed to reach the original effect sizes (d ≈ 0.8 visual, ≈ 1.0 auditory).
- Because ERPs did not track exponents, the effect is attributed to broadband spectral shape. A replication should report that ERP control and the FOOOF fit range explicitly, since 3–55 Hz overlaps alpha and any SSVEP peaks.

### Gaps
- No independent peer-reviewed replication of the stimulus-exponent tracking effect was found, and none with naturalistic (filmed nature) stimuli or with combined audio-visual matched exponents.
- The remaining ~184 k characters of the eLife full text (TRF modelling section, supplementary analyses, effect time course) were not read.
- Unknown whether the exponent tracking generalises to slower stimulus fluctuations (< 1 Hz) or to exponents computed on motion energy rather than luminance.

## Q2. Neural tracking of visual dynamics in natural video (TRF, VESPA, luminance, motion, optical flow)

### Takeaway
Linear system identification of visual EEG responses is established for stochastic luminance and contrast (VESPA, 0–30 Hz) and for motion or optical flow in video and games. In natural movies, motion regressors give clear TRFs while frame-mean luminance often fails, and shot cuts and saccades dominate the variance unless handled explicitly.

### Cited Findings
- VESPA. Lalor, Pearlmutter, Reilly, McDarby & Foxe (2006), "The VESPA: a method for the rapid estimation of a visual evoked potential", NeuroImage 32(4), 1549–1561, DOI 10.1016/j.neuroimage.2006.05.054. Luminance or contrast of a stimulus is modulated by a stochastic waveform with uniform power over 0–30 Hz on a 60 Hz display, and the impulse response is estimated by linear least squares ([Maynooth repository](https://mural.maynoothuniversity.ie/id/eprint/5537/1/BP_vespa%20method.pdf); [VESPA intro](https://golconda.cs.nuim.ie/~barak/papers/VESPA-intro.pdf); [EJN 2007 follow-up](https://mural.maynoothuniversity.ie/id/eprint/1312/1/EJN-VESPA-2007.pdf))
- VESPA follow-ups examined spatial attention, schizophrenia and magno/parvocellular contributions ([Maynooth record](https://mural.maynoothuniversity.ie/5537); [PMC2239299](https://pmc.ncbi.nlm.nih.gov/articles/PMC2239299))
- Broadband random-luminance flicker with reverse correlation recovers an EEG impulse response with an early transient and a longer alpha-linked "echo" component ([search summary of flicker literature, marmoset V1 broadband flicker preprint](https://www.biorxiv.org/content/10.1101/2022.02.05.479227.full.pdf))
- Jessen, Fiedler, Münte & Obleser (2019), NeuroImage, "Quantifying the individual auditory and visual brain response in 7-month-old infants watching a brief cartoon movie", DOI 10.1016/j.neuroimage.2019.116060. N = 52 infants watched a 5 min cartoon, mTRFs fit to audio envelope, motion and luminance. Audio and motion regressors gave clear response functions, the luminance regressor gave no clear response function in infants or adults ([ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1053811919306421); [bioRxiv](https://www.biorxiv.org/content/10.1101/610709.full.pdf))
- Ki, Dmochowski, Touryan & Parra (2021), Eur J Neurosci, DOI 10.1111/ejn.15503. Optical flow (Horn–Schunck) magnitude at each screen location regressed against EEG to give spatially resolved TRFs. Responses were spatially selective across the visual field, with selectivity differing across brain areas and task. Stimulus was a video game ([Wiley](https://onlinelibrary.wiley.com/doi/10.1111/ejn.15503); [bioRxiv](https://www.biorxiv.org/content/10.1101/2021.03.05.434148v1.full))
- Nentwich, Leszczynski, Russ, Parra et al. (2023), Nat Commun 14, 2910, DOI 10.1038/s41467-023-38576-5. Intracranial EEG during movies, TRFs to film cuts, saccades and motion. More channels responded to film cuts and saccades than to stimulus motion, and responses to cuts at semantic event boundaries were strongest in temporal and medial temporal lobe ([Nature Communications](https://www.nature.com/articles/s41467-023-38576-5); [figure](https://www.researchgate.net/figure/More-channels-respond-to-film-cuts-and-saccades-than-to-stimulus-motion-A-Top-row_fig2_370948677))
- A 2026 scalp-EEG preprint reports that semantic novelty, rather than low- or mid-level novelty, modulated fixation-related potentials during full-length movies, using TRFs per feature ([bioRxiv 2026.03.18.712708](https://www.biorxiv.org/content/10.64898/2026.03.18.712708v3.full.pdf))
- Desai et al. (2021), J Neurosci 41(43), 8946, "Generalizable EEG encoding models with naturalistic audiovisual stimuli". With non-speech background sound in movie trailers, the acoustic envelope was adequate to model EEG responses ([J Neurosci](https://www.jneurosci.org/content/41/43/8946); [bioRxiv](https://www.biorxiv.org/content/10.1101/2021.01.15.426856.full.pdf))
- Shot-cut confound. Yao et al. (KU Leuven preprint) argue that earlier correlations between optical flow or temporal contrast and EEG were inflated by shot cuts. Object-based flow features recovered significant correlations in single-shot videos, using lagged features and CCA ([preprint](https://ftp.esat.kuleuven.be/pub/pub/SISTA/yyao/preprint_video_EEG.pdf))
- A 2026 arXiv study found a simple hand-crafted optical-flow feature with linear CCA reached about 90% video-identification accuracy from averaged EEG, outperforming a contrastive deep model on out-of-sample stimuli ([arXiv 2611.26258](https://arxiv.org/html/2611.26258v1))
- Object-masked Farnebäck optical flow has been used as an EEG regressor for visual attention decoding in superimposed videos ([arXiv 2409.12562](https://arxiv.org/pdf/2409.12562))
- A 2026 large EEG dataset of short naturalistic videos related pixel- and frame-averaged luminance to responses with cross-temporal RSA ([arXiv 2608.28768](https://arxiv.org/pdf/2608.28768))

### Inferences
- For single-shot nature footage (sea, fire, trees) without cuts, the main known confound (cuts) is absent, which favours the stimulus class. The remaining risk is that frame-mean luminance alone yields weak TRFs (Jessen 2019), so motion energy or local optical-flow magnitude is the better default regressor.
- Saccades are a strong driver in free viewing (Nentwich 2023). Fixation or eye-tracking-based saccade regressors are needed to separate stimulus tracking from eye-movement responses.
- VESPA shows that a stochastic luminance drive with power spread over 0–30 Hz yields a reliable impulse response in minutes, while drives restricted to 0.1–4 Hz occupy the band where EEG noise (1/f, drifts, blinks) is highest.

### Gaps
- I found no published EEG TRF study on filmed natural scenes (water, fire, foliage) specifically, nor any study comparing TRF strength across nature scene types.
- Effect sizes (prediction r) for visual motion TRFs in adults watching movies were not retrieved.

## Q3. Entrainment to slow visual and auditory rhythms (0.1–4 Hz) and detectability of very slow responses

### Takeaway
Delta-band (1–4 Hz) entrainment to attended rhythmic streams is well established. Evidence for sensory tracking below about 0.5–1 Hz is thin, and one well-powered study (N = 30) found that a 0.1 Hz amplitude-modulated tone produced no 0.1 Hz power or phase-locking, while 0.1 Hz painful heat produced large effects. A pilot null at 0.1–1 Hz for visual drives is consistent with this literature.

### Cited Findings
- Lakatos, Karmos, Mehta, Ulbert & Schroeder (2008), Science 320, 110–113, DOI 10.1126/science.1154735. In macaque V1, delta oscillations entrained to the rhythm of an attended rhythmic stream, increasing response gain for task-relevant input, and delta phase predicted reaction time ([Cornell copy](https://confluence.cornell.edu/download/attachments/89461995/Lakatos%20et%20al.%20-%202008%20-%20Entrainment%20of%20Neuronal%20Oscillations%20as%20a%20Mechanis.pdf))
- Obleser & Kayser (2019), Trends Cogn Sci 23(11), 913–926, DOI 10.1016/j.tics.2019.08.004. Review of entrainment and attentional selection in listening. It separates entrainment in a narrow sense (synchronisation of an endogenous oscillator) from a broad sense (any rhythmic neural tracking) ([PubMed 31606386](https://pubmed.ncbi.nlm.nih.gov/31606386/); [Glasgow eprint](https://eprints.gla.ac.uk/197572/1/197572.pdf))
- Lakatos, Gross & Thut (2019), Curr Biol 29(18), R890–R905, "A new unifying account of the roles of neuronal entrainment", DOI 10.1016/j.cub.2019.07.075 (citation only, not opened in this session)
- Guo, Bufacchi, Novembre, Kilintari, Moayedi, Hu & Iannetti (2020), PLoS Biol, "Ultralow-frequency neural entrainment to pain", DOI 10.1371/journal.pbio.3000491. N = 30, 128-channel EEG, 30 s trials with 0.1 Hz sinusoidal modulation. Nociceptive heat produced 0.1 Hz power increases (t29 > 7.8, d > 1.42) and ITPC peaks (modality main effect F1,29 = 40.15, partial η² = 0.58), source in posterior cingulate, persisting at least 10 s after stimulation and correlating with pain ratings. A 0.1 Hz amplitude-modulated 280 Hz tone produced no 0.1 Hz power or ITPC peak. Authors state they know of no auditory entrainment below 0.5 Hz and propose entrainment is tuned to each modality's temporal statistics ([PLoS Biology, retrieved](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3000491))
- Doelling & Poeppel (2015), PNAS, "Cortical entrainment to music and its modulation by expertise", DOI 10.1073/pnas.1508431112. Non-musicians showed no tracking of music below 1 Hz, which the authors discuss as a possible lower limit of the oscillatory mechanism, partly a signal-to-noise limit ([PNAS](https://www.pnas.org/doi/pdf/10.1073/pnas.1508431112))
- Zhou, Melloni, Poeppel & Ding (2016), Front Hum Neurosci 10, 274. Slow ERP components (N400, P3, P600) can produce spectral peaks near or below 1 Hz, so a spectral peak alone does not prove oscillatory entrainment ([PMC4893549](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4893549/))
- Monto, Palva, Voipio & Palva (2008), J Neurosci 28(33), 8268. Stimulus detection tracked the phase, but not amplitude, of infraslow (0.01–0.1 Hz) EEG fluctuations ([J Neurosci](https://www.jneurosci.org/content/28/33/8268))
- Busch, Dubois & VanRullen (2009), J Neurosci 29(24), 7869. Pre-stimulus phase of ongoing EEG oscillations predicts visual detection, with earlier visual work limited to frequencies below about 2 Hz and visual sub-1 Hz effects untested at the time ([J Neurosci](https://www.jneurosci.org/content/29/24/7869))
- A face-recognition study using a 0.05 Hz visual stimulation rate reports a sub-1 Hz steady-state response that behaves like an evoked steady-state potential (abstract only) ([Neuroscience 2019, S0306452219307110](https://www.sciencedirect.com/science/article/abs/pii/S0306452219307110))
- Slow fluctuations at about 0.07 Hz in speech tracking and alpha power occur during sustained auditory attention, an endogenous attentional rhythm rather than a sensory-following effect ([Commun Biol 2024](https://www.nature.com/articles/s42003-024-06834-x))
- Conventional SSVEP work uses roughly 3.5–75 Hz drives ([Wikipedia overview](https://en.wikipedia.org/wiki/Steady_state_visually_evoked_potential))
- Rhythmic acoustic stimulation can induce slow oscillations during sleep (arXiv preprint) ([arXiv 1407.7999](https://arxiv.org/pdf/1407.7999))

### Inferences
- The 0.1–1 Hz range sits below the lowest robustly documented auditory entrainment (about 0.5–1 Hz) and below what Guo et al. could detect for a 0.1 Hz auditory drive with N = 30 and 30 s trials. A short pilot with luminance drives at 0.1–4 Hz showing no phase-locking matches this pattern, and power analysis should assume small or absent effects below 1 Hz.
- At sub-1 Hz rates the stimulus period approaches trial length, so each trial contains few cycles. ITPC at 0.1 Hz needs long trials (≥ 30 s), many repetitions, DC-coupled or very low high-pass filtering (≤ 0.01 Hz), and control of eye blinks, skin potentials and respiration, which share the band.
- Above about 1 Hz, delta entrainment depends strongly on attention (Lakatos 2008, Obleser & Kayser 2019), so passive viewing of slow drives is expected to give weaker locking than a task that makes the rhythm behaviourally relevant.

### Gaps
- I found no study of breathing-paced (about 0.1–0.3 Hz) visual stimuli with EEG phase-locking as outcome, and no systematic detectability curve of slow luminance modulation SSVEP-like responses from 0.1 to 4 Hz.
- Lakatos et al. 2019 (Curr Biol) was not opened, so its specific claims on lower frequency limits are not reported here.

## Q4. Amplitude-modulated flicker and envelope tracking of SSVEP carriers

### Takeaway
An SSVEP carrier can carry a slow envelope. Evidence shows nonlinear (multiplicative) responses to slow AM envelopes, with envelope-frequency components and doubling, and the SSVEP amplitude itself is non-stationary and attention-dependent by frequency. Dedicated studies of AM-flicker envelope tracking at 0.1–4 Hz were scarce in this search.

### Cited Findings
- A 2019 Scientific Reports study with dichoptic stimulation found that a 25 Hz SSVEP from one eye was modulated by the 2 Hz envelope of AM flicker presented to the other eye, interpreted as nonlinear multiplicative modulation, with envelope-frequency doubling in the SSVEP ([Sci Rep 2019, s41598-019-53286-z](https://www.nature.com/articles/s41598-019-53286-z))
- Keitel, Thut & Gross (2017), NeuroImage 146, 58–70, DOI 10.1016/j.neuroimage.2016.11.043. Visual stimuli whose flicker frequency varied continuously within theta (4–7 Hz), alpha (8–13 Hz) or beta (14–20 Hz) ranges produced sustained EEG–stimulus locking, and spatial attention increased locking for theta and alpha stimulation ([Dundee portal](https://discovery.dundee.ac.uk/en/publications/visual-cortex-responses-reflect-temporal-structure-of-continuous-/); [ResearchGate](https://www.researchgate.net/publication/310582094_Visual_cortex_responses_reflect_temporal_structure_of_continuous_quasi-rhythmic_sensory_stimulation))
- Keitel et al. (2019), NeuroImage, "Spatial attention enhances cortical tracking of quasi-rhythmic visual stimuli". The visual system phase-locks to quasi-rhythmic stimulation across theta, alpha and beta, with attention enhancing synchronisation at lower frequencies ([bioRxiv 689711](https://www.biorxiv.org/content/10.1101/689711v2.full))
- "Stimulus-driven brain rhythms within the alpha band: the attentional-modulation conundrum" (J Neurosci 2019, 39(16), 3119) addresses how attention modulates alpha-band SSVEPs, likely Keitel and colleagues, author list unconfirmed in this session ([J Neurosci](https://www.jneurosci.org/content/39/16/3119))
- "Attention differentially modulates the amplitude of resonance frequencies in the visual cortex" (bioRxiv 518779, likely Gulbinaite, Roozendaal & VanRullen, authors unconfirmed in this session). The sign of attentional SSVEP modulation is frequency-dependent, positive for theta (3–7 Hz) and gamma (30–80 Hz) flicker and negative for alpha (8–13 Hz) flicker ([bioRxiv 518779](https://www.biorxiv.org/content/10.1101/518779v1.full))
- SSVEP amplitudes are not stable over time during sustained flicker, which matters for envelope analyses that assume stationarity ([Sci Rep 2024, s41598-024-59770-5](https://www.nature.com/articles/s41598-024-59770-5))
- Interaction between SSVEPs at nearby flicker frequencies has been characterised ([PMC7093459](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7093459/))
- Flicker with modulation depth reduced to the perceptual threshold (periliminal) still yields frequency-tagged responses usable for spatial attention ([PMC12272217](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12272217/))
- A 2025 preprint using sinusoidal opacity envelopes on textured Gabor flicker reports higher low-frequency SSVEP amplitude and phase consistency for textured stimuli ([bioRxiv 2025.12.12.693875](https://www.biorxiv.org/content/10.64898/2025.12.12.693875v1.full.pdf))

### Inferences
- For a 12 Hz carrier sitting in the alpha band, attention effects can be negative (bioRxiv 518779), and the carrier competes with endogenous alpha. The AM envelope readout (12 Hz power time course correlated with a 0.1–4 Hz envelope) is therefore expected to be noisier than for theta or gamma carriers. A carrier outside alpha (for example 6–7 Hz or > 30 Hz) is a plausible design change.
- The envelope of an AM-SSVEP should be read through demodulation (Hilbert amplitude of the carrier band, then coherence or TRF with the stimulus envelope) as well as through spectral sidebands at carrier ± envelope frequency, since multiplicative nonlinearities and frequency doubling are documented.

### Gaps
- No study found that measures envelope tracking of a 12 Hz AM carrier at 0.1–1 Hz envelope rates, or compares natural envelopes (sea-wave-derived) with sinusoidal envelopes on an SSVEP carrier.
- No methods review of AM-SSVEP demodulation approaches surfaced.

## Q5. Scale-free (1/f) temporal structure in stimuli and brain, complexity matching, criticality

### Takeaway
Auditory cortex (not subcortex) responds preferentially to 1/f-modulated sounds (γ ≈ 1–1.5) in ferret A1, scale-invariant statistics are needed for a synthetic sound to be heard as natural water, and V1 coding adapts to 1/f input. Complexity matching is well documented in behaviour (sensorimotor and interpersonal coordination) and, more recently, between brain, heart and lungs, but direct brain–stimulus complexity matching with natural scenes is largely untested.

### Cited Findings
- Garcia-Lazaro, Ahmed & Schnupp (2006), Curr Biol, "Tuning to natural stimulus dynamics in primary auditory cortex". Anaesthetised ferret A1 neurons responded more strongly and reliably to 1/f modulations than to 1/f^0.5 or 1/f^2, with many neurons firing most for γ between 1 and 1.5 ([Current Biology](https://www.cell.com/current-biology/fulltext/S0960-9822(05)01567-8))
- Garcia-Lazaro, Ahmed & Schnupp (2011), PLoS One 6(8), e22584, DOI 10.1371/journal.pone.0022584. Comparing inferior colliculus, medial geniculate and A1, a clear preference for particular γ values emerged only at cortex ([PLoS One](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0022584); [PMC3151266](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3151266/))
- Geffen, Gervain, Werker & Magnasco (2011), Front Integr Neurosci 5, 15, DOI 10.3389/fnint.2011.00015, "Auditory perception of self-similarity in water sounds". Imposing scale-invariant statistics on an artificial sound was required for it to be perceived as natural and water-like ([Frontiers](https://www.frontiersin.org/journals/integrative-neuroscience/articles/10.3389/fnint.2011.00015/full))
- Yu & Lee (NIPS 2004), "What do V1 neurons like about natural signals". Macaque V1 coding adapts to the scale-invariant 1/f power law of long-term input ([CMU PDF](https://www.cnbc.cmu.edu/~tai/papers/yu_lee_nips04b.pdf)). The related Yu, Romero & Lee (2005) PRL paper on preference for 1/f signals was not retrieved
- Borges et al. (2019), Sci Rep, "Scaling behaviour in music and cortical dynamics interplay to mediate music listening pleasure". Links scaling exponents of music and of cortical dynamics to listening pleasure, and summarises that subcortical neurons are tuned to various 1/f^β while cortex favours 1/f ([Sci Rep, s41598-019-54060-x](https://www.nature.com/articles/s41598-019-54060-x))
- Isolated neurons' intrinsic dynamics can be entrained by natural-like (scale-free) input ([arXiv 1301.7747](https://arxiv.org/pdf/1301.7747))
- Complexity matching. West and colleagues propose maximal information transfer between two complex networks when their complexity (scaling indices) is matched ([arXiv 1806.08808, "Complexity Matching and Requisite Variety"](https://arxiv.org/pdf/1806.08808)). Delignières & Marmelat (2012), Crit Rev Biomed Eng 40, 485–500, review fractal fluctuations and complexity ([ResearchGate](https://www.researchgate.net/publication/234722059_Fractal_Fluctuations_and_Complexity_Current_Debates_and_Future_Challenges))
- Marmelat & Delignières (2012), Exp Brain Res, "Strong anticipation: complexity matching in interpersonal coordination". Dyads swinging pendula matched their fractal exponents, with significantly less matching under weak coupling ([PDF](https://didierdelignieres.com/wp-content/uploads/2016/03/marmelat_delignieres_2012.pdf)). Marmelat's thesis examined synchronisation with fractal (1/f) metronomes ([thesis PDF](https://didierdelignieres.com/wp-content/uploads/2016/03/thesevivienmarmelat.pdf))
- Complexity matching strength depends on the amount of perceivable information (coupling strength) ([ScienceDirect 2018](https://www.sciencedirect.com/science/article/abs/pii/S0167945718308042))
- Mahmoodi, Kerick, Grigolini, Franaszczuk & West (2023), Sci Rep, "Complexity synchronization: a measure of interaction between the brain, heart and lungs", DOI 10.1038/s41598-023-38622-8. Scaling indices of EEG, heartbeat and respiration co-vary over time ([Sci Rep](https://www.nature.com/articles/s41598-023-38622-8); [arXiv 2210.16675](https://arxiv.org/pdf/2210.16675))

### Inferences
- The A1 tuning result (γ ≈ 1–1.5) and the water-sound perception result together suggest that sea-wave sounds sit near the statistics the auditory cortex prefers. That makes them a principled "natural" condition against which 1/f^0 and 1/f^2 surrogates can be compared, mirroring Waschke's χ = 0–3 design.
- Complexity synchronization across EEG, heart and lungs (Mahmoodi 2023) offers a ready analysis frame for the lab's EEG–HRV–respiration data, with the stimulus scaling index as an added channel.

### Gaps
- I found no human EEG study testing complexity matching between a natural visual or auditory scene and brain scaling exponents (DFA, aperiodic slope) over minutes.
- Criticality and naturalistic input (for example, whether natural 1/f input moves cortical dynamics toward criticality markers such as neuronal avalanches or long-range temporal correlations) was not covered by retrieved sources.
- The outcome of Marmelat's 1/f-metronome experiments was not retrieved.

## Q6. Neural tracking of natural soundscapes, sea waves and water sounds

### Takeaway
Envelope-based EEG encoding models work for non-speech sounds and soundscapes, with weaker tracking than for speech. Physiological studies of water and ocean sounds report lower heart rate and respiration and higher HRV, with small samples and mixed EEG results. No study found tracks the envelope of sea-wave sound in EEG.

### Cited Findings
- A 2024 eNeuro study, "Exploring relevant features for EEG-based investigation of sound perception in naturalistic soundscapes", tested whether envelope and spectrogram features that work for speech extend to non-speech soundscapes (full text blocked, numbers not retrieved) ([eNeuro 12(1), ENEURO.0287-24.2024](https://www.eneuro.org/content/12/1/ENEURO.0287-24.2024))
- An amplitude-binned envelope model improved EEG response prediction in naturalistic soundscapes, and separating speech from non-speech components may help (preprint) ([ResearchGate](https://www.researchgate.net/publication/399155807_Amplitude-Binned_Envelope_Modeling_for_EEG_Response_Prediction_in_Naturalistic_Soundscapes))
- Desai et al. (2021), J Neurosci. In movie trailers, the envelope was adequate to model EEG responses to non-speech background sound ([J Neurosci](https://www.jneurosci.org/content/41/43/8946)); see also Desai's 2020 dissertation ([UT repository](https://repositories.lib.utexas.edu/server/api/core/bitstreams/eb7e5429-79dc-4688-8962-1e1fce196c6b/content))
- Edström et al. (2026), Eur J Neurosci, DOI 10.1111/ejn.70598. Attended spoken words were decoded from EEG better than environmental sounds, and envelope decoding for environmental sounds peaked at 80–120 ms lags with about 61% accuracy ([Wiley](https://onlinelibrary.wiley.com/doi/10.1111/ejn.70598))
- Auditory chimera work separates general auditory from speech-specific contributions to cortical envelope tracking ([PMC9581567](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9581567/))
- A 2025 pilot EEG study used a soundscape of rustling leaves, birdsong and flowing water against urban noise and silence, without reporting envelope tracking ([bioRxiv 2025.11.04.685163](https://www.biorxiv.org/content/10.1101/2025.11.04.685163.full.pdf))
- Forest-park study (2024, Sci Rep, DOI 10.1038/s41598-024-67812-1). Among natural soundscapes, water sounds had the largest effect on heart rate and respiratory rate. The same paper rated ocean-wave restoration quality lowest among the tested sounds ([Sci Rep](https://www.nature.com/articles/s41598-024-67812-1))
- Coastal audiovisual VR study (2026, Sci Rep), N = 40 students. The coastal boardwalk with ocean-wave sound gave the highest RMSSD and SDNN, and ocean-wave sound restored better than music ([Sci Rep](https://www.nature.com/articles/s41598-026-65567-5))
- A 33-participant study found higher T5–T6 EEG coherence during ocean-wave and waterfall sounds than during helicopter sound ([PWVAS](https://pwvas.org/index.php/pwvas/article/view/1122))
- Lab study of soundscape restoration reports physiological recovery measures (skin conductance, HRV, EEG alpha/beta) under natural sounds ([Restorative potential of soundscapes](https://www.researchgate.net/publication/274264389_The_restorative_potential_of_soundscapes_A_physiological_investigation); [Landscape Urban Plan sensitivity analysis](https://www.sciencedirect.com/science/article/abs/pii/S0169204619303792))
- Breathing pattern changes alter EEG–HRV interactions, a confound for any EEG–HRV–respiration coupling during slow-wave sounds ([PMC7724429](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7724429/))

### Inferences
- Sea-wave sound has a slow (about 0.05–0.2 Hz) swell envelope and faster broadband crash transients. Based on Guo 2020 and Doelling 2015, cortical EEG should track the crash onsets (onset or envelope-derivative TRF, 1–8 Hz) far better than the slow swell. Slow swell coupling is more likely to appear in respiration and HRV, if anywhere.
- Restoration and HRV studies measure state averages, while the lab's question is moment-to-moment coupling, so these studies give context but no estimates of coupling effect sizes.

### Gaps
- No EEG TRF or envelope-tracking study of sea-wave, rain or fire sounds was found.
- No study found that tests respiration or heart-rate phase-locking to the swell envelope of ocean sounds.
- Prediction accuracies (r values) for soundscape TRFs from the eNeuro study were not retrieved.

## Q7. Where nature-dynamics tracking sits and what is missing

### Takeaway
The building blocks exist (VESPA and TRF methods for visual input, envelope TRFs for non-speech audio, exponent tracking for 1/f statistics, cortical tuning to 1/f sound, complexity matching across body systems), but they have not been combined for filmed nature scenes. The main empirical gap is a demonstration that EEG tracks continuous dynamics of real nature stimuli beyond onset and cut responses.

### Cited Findings
- Exponent tracking has been shown only for synthetic 1/f-modulated noise with matched carriers ([Waschke 2021](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8585481/fullTextXML))
- In naturalistic video, motion regressors outperform luminance, and cuts and saccades dominate neural variance ([Jessen 2019](https://www.sciencedirect.com/science/article/abs/pii/S1053811919306421); [Nentwich 2023](https://www.nature.com/articles/s41467-023-38576-5); [Yao preprint](https://ftp.esat.kuleuven.be/pub/pub/SISTA/yyao/preprint_video_EEG.pdf))
- Sub-0.5 Hz auditory entrainment has no supporting evidence, and a 0.1 Hz auditory AM drive was null in N = 30 ([Guo 2020](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3000491))
- Cortical neurons prefer 1/f sound statistics, and scale invariance makes synthetic sound sound like water ([Garcia-Lazaro 2011](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0022584); [Geffen 2011](https://www.frontiersin.org/journals/integrative-neuroscience/articles/10.3389/fnint.2011.00015/full))
- EEG, heart and lung scaling indices co-vary ([Mahmoodi 2023](https://www.nature.com/articles/s41598-023-38622-8))

### Inferences
- The most defensible near-term contributions are (1) a Waschke replication with naturalistic stimuli whose exponents are measured and matched, including phase-scrambled surrogates of the same clips at χ = 0–3, (2) visual motion-energy and audio-onset TRFs on single-shot nature clips with saccade regressors, and (3) testing whether slow (< 0.5 Hz) nature dynamics couple to respiration and HRV rather than to cortical phase.
- Given the pilot null at 0.1–4 Hz and the literature lower bound, slow visual drives are better analysed as envelopes on a carrier outside alpha, or as TRF regressors on broadband natural input, than as standalone sub-1 Hz SSVEPs.

### Gaps
- No study combines audio, video, EEG, HRV and respiration coupling to the same natural scene dynamics.
- No normative data exist for the 1/f exponents of luminance, motion energy and audio envelope across nature scene categories (sea, fire, trees) in the frequency band used for EEG exponent fitting.
- Criticality frameworks (long-range temporal correlations, avalanches) applied to naturalistic nature input were not found in this search.
