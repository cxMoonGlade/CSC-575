"""Read frozen metadata and source hashes; do not run feature extraction or fits."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
STUDY = ROOT / "results/whole_change/overlap_context"
UPSTREAM = ROOT.parent / "external/strumming-model"
SITE = ROOT.parent / ".venv-strumming/lib/python3.12/site-packages"
INPUTS = {}


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def track(path, expected=None):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    value = digest.hexdigest()
    if expected is not None:
        assert value == expected, str(path)
    INPUTS[relative(path)] = value
    return value


def read(path, expected=None):
    track(path, expected)
    return json.loads(Path(path).read_text())


def main():
    started = time.perf_counter()
    track(__file__)
    freeze = read(STUDY / "freeze.json")
    manifest = read(STUDY / "manifest.json", freeze["manifest_sha256"])
    complete = read(STUDY / "replay_complete.json")
    artifacts = read(STUDY / "replay_artifacts.json", complete["artifacts_sha256"])
    context = read(STUDY / "replay/context.json", artifacts[relative(STUDY / "replay/context.json")])
    assert complete["status"] == "complete" and complete["all_original_outputs_exact"]
    track(context["checkpoint_path"], context["checkpoint_sha256"])
    sources = []
    specifications = [
        (UPSTREAM / "klangio/modules/strumming_crnn/model.py", [[1, 156], [269, 367]], "Relevant acoustic blocks, chord/strum computation graph and constructors read; unrelated RegressionCRNN body not fully reviewed."),
        (UPSTREAM / "klangio/modules/strumming_crnn/lit.py", [[1, 140], [237, 342]], "Wrapper construction, final losses, peak detection and chord lookup read."),
        (UPSTREAM / "klangio/modules/strumming_crnn/data.py", [[118, 211]], "TargetProcessorWithChords target construction read; full training-data loader not re-audited."),
        (UPSTREAM / "klangio/modules/strumming_crnn/config.py", [[1, 43]], "Complete configuration defaults read; actual runtime values checked against saved context."),
        (UPSTREAM / "klangio/modules/strumming_crnn/infer_utils.py", [[1, 113]], "Complete enframe, deframe and forward functions read."),
        (ROOT / "chordrec/strum_external.py", [[1, 208]], "Complete model loading, warmup, frame cropping and predict_audio path read; CLI excluded."),
        (ROOT / "chordrec/projection.py", [[1, 84]], "Complete projection extraction and chroma construction read."),
        (ROOT / "chordrec/harmonic.py", [[1, 44]], "Only the note_dictionary dependency is relevant to projection; NNLS branch is not used."),
        (ROOT / "chordrec/audio.py", [[1, 120]], "Normalization and baseline temporal conventions read; projected cache uses projection.py extraction."),
        (ROOT / "chordrec/model.py", [[1, 20]], "Triad class order and template definition read."),
        (ROOT / "chordrec/complement_decode.py", [[1, 37]], "Complete existing event-cell projection pooling read."),
        (HERE / "overlap_context_replay.py", [[96, 158], [314, 409], [412, 500]], "Existing capture, retained mapping, exact-output checks and completion provenance read."),
        (HERE / "anchor_temporal.py", [[19, 37], [310, 317], [385, 395]], "Existing projection configuration, archive schema and consistency tolerance read."),
        (SITE / "torchlibrosa/stft.py", [[155, 246], [634, 732]], "Installed STFT, power spectrogram and logmel paths read; no network execution."),
        (SITE / "torch/nn/modules/module.py", [[1625, 1688], [1770, 1832]], "Installed pre-hook contract and dispatch read."),
        (SITE / "torch/nn/modules/batchnorm.py", [[32, 85], [140, 208]], "Installed argument defaults and eval running-buffer behavior read."),
    ]
    for path, lines, depth in specifications:
        expected = None
        if path.is_relative_to(UPSTREAM):
            expected = context["source_sha256"][str(path.relative_to(UPSTREAM))]
        elif relative(path) in freeze["sources"]:
            expected = freeze["sources"][relative(path)]
        sources.append(dict(path=relative(path), sha256=track(path, expected), read_lines=lines,
                            reading_depth=depth, historical_sha_verified=expected is not None))
    totals, datasets, rows = Counter(), {}, []
    for record in manifest["records"]:
        repro_path = STUDY / "replay" / record["id"] / "reproduction.json"
        repro = read(repro_path, artifacts[relative(repro_path)])
        length = repro["actual_resampled_samples"]
        padded = ((length + 159999) // 160000) * 160000
        segments = 2 * (padded // 160000) - 1
        uncropped = min(length, 1001 if segments == 1 else padded // 160)
        assert repro["segment_count"] == segments and repro["padded_samples"] == padded
        assert uncropped == record["native_validation"]["raw_frames"]
        cropped = record["native_validation"]["frames"]
        events_path = ROOT / record["native"]["events"]
        track(events_path, record["native_sha256"]["events"])
        with np.load(events_path, allow_pickle=False) as data:
            times, indices = data["times"], data["indices"]
        assert np.array_equal(indices, np.rint(times * 100).astype(int))
        assert len(times) == record["event_count"] and np.all(indices < uncropped)
        projection_path = ROOT / record["projection"]
        track(projection_path, freeze["inputs"][record["projection"]])
        with np.load(projection_path, allow_pickle=False) as data:
            ptimes = data["times"]
            pduration = float(data["duration"])
            # Read only the stored shape, clock and duration; no new chroma calculation.
            pshape = data["chroma"].shape
        assert pshape == (12, len(ptimes)) and pduration == record["duration"]
        assert np.array_equal(ptimes, np.arange(len(ptimes), dtype=np.float64) * 512 / 22050)
        assert 0 <= ptimes[-1] <= pduration
        values = dict(records=1, segments=segments, segment_frames=segments * 1001,
            raw_deframed_frames=uncropped, cropped_frames=cropped, events=len(times),
            event_indices_outside_cropped_frames=int(np.sum(indices >= cropped)),
            event_centres_at_or_after_audio_end=int(np.sum(indices / 100 >= pduration)),
            projection_frames=len(ptimes), resampled_samples=length, single_segment_records=int(segments == 1))
        totals.update(values)
        datasets.setdefault(record["dataset"], Counter()).update(values)
        rows.append(dict(id=record["id"], dataset=record["dataset"], **values,
                         segment_float32_bytes=segments * 1001 * 768 * 4,
                         raw_deframed_float32_bytes=uncropped * 768 * 4,
                         cropped_float32_bytes=cropped * 768 * 4))
    assert totals["records"] == 418 and totals["events"] == 38567
    sizes = {key: dict(bytes=totals[key] * 768 * 4, GiB=totals[key] * 768 * 4 / 2**30)
             for key in ("segment_frames", "raw_deframed_frames", "cropped_frames", "events")}
    sizes["segment_plus_raw_deframed"] = dict(bytes=sizes["segment_frames"]["bytes"] + sizes["raw_deframed_frames"]["bytes"])
    sizes["segment_plus_raw_deframed"]["GiB"] = sizes["segment_plus_raw_deframed"]["bytes"] / 2**30
    output = dict(
        status="source_and_cached_geometry_review_complete_not_an_experiment",
        analysis_frameworks=["creative-thinking-for-research: problem reformulation", "creative-thinking-for-research: constraint audit"],
        question="Can a fixed local acoustic representation support sustained chord identity while the released event locator stays unchanged?",
        scope=dict(records=418, source_groups=145, labels_or_targets_semantically_read=False,
                   waveform_read=False, network_loaded=False, network_forward=False, features_extracted=False,
                   trained_models=0, frozen_sources_modified=False, protocol_frozen=False),
        sources=sources, input_sha256=INPUTS,
        runtime_context={key: context[key] for key in ("source_commit", "checkpoint_path", "checkpoint_sha256", "versions", "device", "device_name", "cpu_threads")},
        unique_representation=dict(
            module="loaded_lightning_model.model.chords_model.gru", capture="forward_pre_hook, args[0], independent detached CPU copy, return None; remove hook in finally",
            shape_per_original_batch=[1, 1001, 768], tensor_semantics="ReLU output after frequency-flattening fc5 and bn5; eval dropout is inactive. These channels are features, not chord classes.",
            path="229 mel bins -> four frequency-only pools: 114,57,28,14 -> 128*14=1792 -> fc5 768 -> bn5 -> ReLU -> inactive eval dropout -> first bidirectional GRU",
            normalization="16 kHz mono; centred 2048 Hann power STFT, hop160, reflect padding; 229 logmel bands from30 to8000 Hz; 10log10(max(power,1e-10)), ref1, top_db=None. bn0 and convolution BN use frozen affine/running statistics in eval. No per-record unit-norm normalization is present.",
            constructor_detail="bn0 and ConvBlock bn1/bn2 pass 0.01 as the second positional BatchNorm2d argument: eps=0.01, default momentum=0.1. bn5 uses keyword momentum=0.01 and default eps=1e-5. Preserve these exact original constructors and buffers.",
            temporal_support=dict(conv_radius_frames=8, hop_samples=160, stft_samples=2048,
                nominal_inclusive_sample_range="[160*g-2304, 160*g+2303] in the resampled waveform, away from segment boundaries",
                conservative_radius_seconds=.144, local_complete_indices=[15, 985],
                boundary="Local convolution padding and segment STFT reflection apply near segment edges. Real audio can end inside the zero-padded last segment. Keep boundary flags; do not silently discard these rows.",
                native_waveform_boundary="The 288 ms nominal support is on the resampled signal. The upstream resampling filter also uses neighboring native samples; its exact native-input support was not derived here."),
            original_training="Only final E and strum S are supervised. data.py187 makes a four-frame chord pulse; lit.py118-121 applies BCE to final E. The intermediate 24-vector is overwritten after the final GRU and has no direct class loss. The proposed pre-GRU features still inherit that original training."),
        clock_and_tail=dict(
            segment_mapping="L is the actual librosa-resampled sample count; P=160000*ceil(L/160000); N=2*(P/160000)-1. Segment i starts at80000*i samples; local frame k maps to global g=500*i+k.",
            deframe="N=1 retains all1001 frames. For N>1 drop each k=1000 endpoint, retain first segment k0:750, middle k250:750, last k250:1000. Apply the original [:L] slice, whose unit is samples rather than frames; do not silently repair it.",
            native_lookup="Detector runs on original uncropped deframed outputs. Keep original t with0<=t<duration, stable sort(t,original_index), and indices=rint(100*t). Index new features from the same uncropped representation. Detector labels do not determine its event times.",
            cropped_view="frames.npz keeps centres g/100<original duration; this is not the array used for native index lookup. Prefix N, duplicate-time behavior and hold-until-next-event output conventions stay explicit.",
            observed_tail_counts={key: totals[key] for key in ("event_indices_outside_cropped_frames", "event_centres_at_or_after_audio_end")}),
        projection_alignment=dict(
            representation="Use the existing cached12-dimensional projected chroma. extract_projected_features returns it under harmonic; saved caches name it chroma. This is independent decay-zero note-profile projection, not the NNLS harmonic branch and not generic STFT-chroma.",
            configuration=dict(sample_rate=22050, hop_length=512, n_fft_long=8192, midi_min=36, n_octaves=5),
            construction="Magnitude STFT with zero padding; full-record tuning estimate; project60 note profiles independently; fold modulo12; L2-normalize columns when norm>1e-12, otherwise zeros. Cached dtype float64. Tuning makes this representation depend on the full recording.",
            timing="Centre j*512/22050. Existing projection_cells treats midpoint-bounded frame cells as piecewise constant, first edge0 and last edge audio duration; it integrates chroma over exact native event cells then applies the24 triad templates.",
            continuous_alignment_possible="For neural centres strictly inside the audio, evaluate that same piecewise-constant chroma function at g/100, with a fixed right-cell convention at exact midpoints. This is a proposed deterministic alignment, not an implemented or frozen new readout.",
            unresolved="Native indices can lie outside the true-audio crop. A future protocol must define their projection support without clipping, removing them, or pretending padded neural support is real. Point lookup versus event-cell averaging and post-readout averaging are also still undecided; all training-density controls must use the same prediction operation.",
            non_equivalence="Neural and projected windows, padding, resampling and tuning differ. Matching file clocks does not make their acoustic supports equal. No cross-channel acoustic synchronization is assumed."),
        preservation_and_freezing=dict(
            static_result="A read-only pre-hook can leave the original tensor and execution graph unchanged. It adds no forward calls within a run.",
            empirical_status="Bit-exact preservation with this new hook is not yet tested. n16 already reproduced all original outputs exactly with a different capture hook; that supports feasibility but is not a substitute for the new check.",
            required_check="After authorization, run the original adapter and require exact original raw E/S, frames/events arrays, event indices and CSV predictions; validate one capture per original segment, finite float32 shape and unchanged parameter/buffer hashes. No relaxed tolerance or updated event detector.",
            trainable_boundary="Only the new linear softmax head and any explicitly fixed training-only preprocessing may be fitted. All original CNN, BN buffers, strum branch, recurrent layers and detector settings remain frozen/eval. New-head fitting must not call train() on the backbone. New inference can use its own24-class logits but never alter event timing.",
            cache_limit="Existing n16 segment arrays save only final24+3 outputs. They cannot reconstruct768-dimensional pre-GRU activations; obtaining the features requires a new authorized forward pass."),
        geometry_counts=dict(totals), datasets={k: dict(v) for k,v in datasets.items()}, per_record_geometry=rows,
        storage_estimates=dict(float32_uncompressed=sizes,
            max_record_segment_bytes=max(r["segment_float32_bytes"] for r in rows),
            max_record_segment_plus_raw_bytes=max(r["segment_float32_bytes"]+r["raw_deframed_float32_bytes"] for r in rows),
            scope="Tensor payload only; no compression benefit assumed. Headers, clocks, original outputs, audit snapshots and training copies are additional. Float64 training materialization doubles these float32 payloads."),
        compute_estimates=dict(required_new_corpus_segment_forwards=totals["segments"], additional_forwards_from_hook=0,
            hook_work="Copy N*1001*768 float32 values from device to host, then write and hash. Retaining both segment and deframed arrays duplicates storage; process recordings sequentially to bound capture memory.",
            per_pass_dense_24class_MAC_upper={str(d): totals["cropped_frames"]*d*24 for d in (12,768,780)},
            per_pass_native_24class_MAC={str(d): totals["events"]*d*24 for d in (12,768,780)},
            gram_weighted_outer_product_terms=totals["cropped_frames"]*781*781,
            raw_head_parameters_with_bias={"P12":13*24,"F768":769*24,"F768_P12":781*24},
            effective_class_centered_parameters={"P12":13*23,"F768":769*23,"F768_P12":781*23},
            runtime_seconds=None, optimizer_iterations=None,
            scope="Multiply-accumulate counts are algebraic estimates, not timings. Backward gradients, group/fold preprocessing, probability evaluation, repeated optimizer passes, IO, extraction and all prior-model branches add cost. No compute saving from dropping old GRUs has been measured or authorized."),
        capacity_and_penalty_review=dict(
            minimum_contrast="Unrestricted linear P-only, F-only and combined heads must share targets, group folds, prediction operation and a predeclared comparable functional penalty. Compare combined to both singles. This tests linearly usable representation complementarity, not independent physical information.",
            redundancy_null="If F=A*P+c globally, all three augmented linear spans add no functions beyond P. Padding or a fixed redundant linear lift of P cannot increase a linear head's function family; use a synthetic identity check rather than adding a real-data dimensionality search.",
            warning="Ordinary coefficient L2 can give duplicate features cheaper penalty. Larger dimensionality, changed regularization, or optimization failures can then mimic complementary evidence. Equal parameter counts alone do not fix this.",
            logit_energy_option="For one fixed unlabeled distribution over training-group audio time, class-center logits and penalize their mean squared norm, including bias. R=tr(Theta^T G Theta), with G the weighted augmented-input second moment. Dense and sparse versions must share this distribution. This is under review, not selected.",
            invariance="Under exact globally redundant columns or invertible feature reparameterization, the attainable logits and this function-space penalty are unchanged. A positive out-of-group gain cannot be explained just by duplicating the same global linear information under an exactly solved invariant objective.",
            rank_counterexample="Training x1=x2=1, test(x1,x2)=(1,0): min-Euclidean-norm coefficients spread a training score equally, giving half the single-x1 test score. Gram-null directions are unconstrained by both empirical risk and energy; setting them to zero is an extrapolation convention. Training-only collinearity does not imply global redundancy or test invariance.",
            numeric_and_cost_choices="An eigenspace cutoff, handling of Gram-null test components, class-centering, and feature/preconditioner estimates must be fixed using training inputs only. Explicit Gram costs O(N*d^2); direct logit-energy/analytic-gradient evaluation avoids forming it but sparse fits still scan the full penalty distribution. Neither solver nor threshold is frozen here.",
            claim_limit="Even a well-controlled combined gain can reflect a richer linear decoding of information already present nonlinearly in chroma. It does not prove that the neural representation contains a separate physical cue or that pulse supervision caused prior errors."),
        unresolved_before_execution=[
            "Exact continuous and sparse target cells, group weights, and class support; data feasibility is a separate review.",
            "A single prediction-time alignment/readout including native indices beyond the true crop; no outcomes may choose this rule.",
            "Preprocessing, loss, functional penalty, optimizer and finite numerical acceptance with no parameter search.",
            "Whether storing both full segment and deframed768 tensors is justified by the audit scope and available disk.",
            "Mechanical hook reproduction on the unchanged runtime, followed by a full extraction freeze if authorized.",
            "Newly frozen confirmation material remains required for an eventual method claim; current418 files and pretrained exposure remain development evidence."],
        review_wall_seconds_before_write=time.perf_counter()-started,
        cost_boundary="This measured script only reads saved metadata/arrays and hashes source/checkpoint bytes. Earlier manual code reading and diagnostic previews were not timed; no new model or feature cost has been incurred.")
    destination = HERE / "sustained_identity_source_feasibility.json"
    with destination.open("x") as stream:
        json.dump(output, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(status=output["status"], counts=dict(totals), storage=sizes,
                         source_sha256=track(__file__), output_sha256=track(destination))))


if __name__ == "__main__":
    main()
