"""Build a local listening review with hidden labels and unchanged source audio."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from chordrec.run import read_intervals, save_json
from chordrec.strum_data import read_strums

CASES = (
    ("recording_4005", "onset_confirmation_exposed", "klangio_onset_mechanisms"),
    ("recording_4025", "onset_confirmation_exposed", "klangio_onset_mechanisms"),
    ("recording_4013", "confirmation", "klangio_complementarity"),
    ("recording_4028", "confirmation", "klangio_complementarity"),
)
FIELDS = ("recording", "cue_id", "start_seconds", "end_seconds", "channel", "heard_chord",
          "uncertain", "comments", "labels_revealed_before_entry")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def at(intervals, time):
    return next((label for start, end, label in intervals if start <= time < end), "unscored")


def format_time(seconds):
    return f"{int(seconds) // 60}:{seconds % 60:04.1f}"


STYLE = """
*{box-sizing:border-box}body{font-family:system-ui,sans-serif;background:#f5f6f7;color:#202a35;max-width:1080px;margin:auto;padding:24px;line-height:1.45}
h1{font-size:1.8rem;margin:0 0 8px}h2{font-size:1.2rem;margin:0 0 12px}p{margin:8px 0 14px}.subtle{color:#526170;font-size:.92rem}
.card,.notes{background:white;border:1px solid #d7dde4;border-radius:9px;padding:20px;margin:20px 0}.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
audio{width:100%;margin:14px 0}button,select,input,textarea{font:inherit}button,select{padding:7px 11px;border:1px solid #b8c3cf;border-radius:5px;background:#fff;color:#173d60;cursor:pointer}
button:hover,button:focus{background:#e9f1f8}button.active{background:#1d537e;color:white}.cues{display:flex;gap:7px;flex-wrap:wrap;margin:12px 0}.cue{font-size:.88rem;min-width:90px}
label{display:block;margin:8px 0}.toolbar label{margin:0}input,textarea{width:100%;padding:9px;border:1px solid #b8c3cf;border-radius:4px}textarea{min-height:65px}.fields{display:grid;grid-template-columns:2fr 1fr;gap:16px}
details{margin-top:18px;padding-top:10px;border-top:1px solid #e0e4e8}summary{cursor:pointer;color:#375b7a}table{width:100%;border-collapse:collapse;font-size:.83rem;margin:10px 0}td,th{padding:6px;border:1px solid #dce1e7;text-align:left}th{background:#f2f5f8}.tablewrap{overflow:auto}.hashes{font-family:monospace;font-size:.72rem;overflow-wrap:anywhere}a{color:#175a8b}#note-status{min-height:1.4em}.status{min-height:1.4em;font-size:.88rem}
@media(max-width:650px){body{padding:12px}.fields{grid-template-columns:1fr}.card,.notes{padding:14px}}
"""

SCRIPT = r"""
'use strict';
const payload=JSON.parse(document.getElementById('review-data').textContent);
const notes=new Map(), players=new Map(), revealed=new Set();
let activeCue=null;
const text=(id,value)=>{document.getElementById(id).textContent=value;};
const displayTime=(t)=>`${Math.floor(t/60)}:${(t%60).toFixed(1).padStart(4,'0')}`;
function saveNote(){
  if(!activeCue)return;
  const heard=document.getElementById('heard-chord').value;
  const uncertainty=document.getElementById('uncertain').value;
  const comments=document.getElementById('comments').value;
  const previous=notes.get(activeCue.cue_id);
  const hasContent=heard!==''||uncertainty!==''||comments!=='';
  if(!hasContent){notes.delete(activeCue.cue_id);return;}
  notes.set(activeCue.cue_id,{...activeCue,channel:players.get(activeCue.recording).channel,
    heard_chord:heard,uncertain:uncertainty,comments,
    labels_revealed_before_entry:revealed.has(activeCue.recording)?'yes':'no'});
  text('note-status',`${notes.size} cue(s) have notes. Download CSV to save them.`);
}
function selectCue(cue){
  saveNote();activeCue=cue;
  const entry=notes.get(cue.cue_id);
  document.getElementById('heard-chord').value=entry?.heard_chord??'';
  document.getElementById('uncertain').value=entry?.uncertain??'';
  document.getElementById('comments').value=entry?.comments??'';
  text('selected-cue',`${cue.recording}: ${displayTime(cue.start_seconds)}–${displayTime(cue.end_seconds)}`);
  document.getElementById('entry-fields').disabled=false;
  document.querySelectorAll('.cue').forEach(button=>button.classList.toggle('active',button.dataset.cue===cue.cue_id));
}
function pauseOthers(current){players.forEach(player=>{if(player!==current)player.audio.pause();});}
function play(player){pauseOthers(player);player.audio.play().catch(()=>text(`status-${player.recording}`,'Press the audio play button to start playback.'));}
payload.recordings.forEach(recording=>{
  const id=recording.recording, audio=document.getElementById(`audio-${id}`);
  const player={recording:id,audio,channel:'phone',clipEnd:null};players.set(id,player);
  audio.src=recording.audio.phone;
  audio.addEventListener('play',()=>pauseOthers(player));
  audio.addEventListener('timeupdate',()=>{
    if(player.clipEnd!==null&&audio.currentTime>=player.clipEnd){audio.pause();player.clipEnd=null;}
  });
  audio.addEventListener('error',()=>text(`status-${id}`,'Audio could not be loaded by this browser. The original WAV is embedded in this file.'));
  document.getElementById(`channel-${id}`).addEventListener('change',event=>{
    saveNote();const time=audio.currentTime,wasPlaying=!audio.paused;
    audio.pause();player.channel=event.target.value;
    audio.addEventListener('loadedmetadata',()=>{audio.currentTime=Math.min(time,audio.duration);if(wasPlaying)play(player);},{once:true});
    audio.src=recording.audio[player.channel];audio.load();
  });
  document.getElementById(`full-${id}`).addEventListener('click',()=>{player.clipEnd=null;play(player);});
  document.getElementById(`restart-${id}`).addEventListener('click',()=>{player.clipEnd=null;audio.currentTime=0;play(player);});
  document.getElementById(`reveal-${id}`).addEventListener('toggle',event=>{
    if(event.target.open){saveNote();revealed.add(id);text(`status-${id}`,'Existing labels are now visible. Listening notes remain separate from the annotations.');}
  });
  recording.cues.forEach(cue=>{
    document.querySelector(`[data-cue="${cue.cue_id}"]`).addEventListener('click',()=>{
      selectCue(cue);audio.currentTime=cue.start_seconds;player.clipEnd=cue.end_seconds;play(player);
      text(`status-${id}`,`Playing cue ${cue.cue_id.split('_').at(-1)}: ${displayTime(cue.start_seconds)}–${displayTime(cue.end_seconds)}.`);
    });
  });
});
['heard-chord','uncertain','comments'].forEach(id=>document.getElementById(id).addEventListener('input',saveNote));
function csvCell(value){return '"'+String(value??'').replaceAll('"','""')+'"';}
document.getElementById('download-notes').addEventListener('click',()=>{
  saveNote();const lines=[payload.csv_fields.map(csvCell).join(',')];
  payload.recordings.flatMap(r=>r.cues).forEach(cue=>{
    const row=notes.get(cue.cue_id)??cue;
    lines.push(payload.csv_fields.map(field=>csvCell(row[field])).join(','));
  });
  const blob=new Blob(['\uFEFF'+lines.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'});
  const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='listening_review.csv';link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
});
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/reference_review")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    payload, records, blank_rows, cards, hashes = [], [], [], [], {}
    total_seconds = 0
    for recording, stratum, dataset in CASES:
        manifest_path = ROOT / "docs/datasets" / dataset / "manifest.json"
        source = next(r for r in json.loads(manifest_path.read_text())["records"] if r["recording"] == recording)
        annotation_path = ROOT / source["annotation"]
        events = read_strums(annotation_path)
        labels = {}
        audio_data, audio_sources = {}, {}
        for channel in ("phone", "line"):
            audio = ROOT / source[channel + "_audio"]
            data = audio.read_bytes()
            audio_data[channel] = "data:audio/wav;base64," + base64.b64encode(data).decode("ascii")
            info = sf.info(audio)
            audio_sources[channel] = {"path": str(audio.relative_to(ROOT)), "sha256": sha(audio), "bytes": len(data),
                                      "duration_seconds": info.duration, "sample_rate": info.samplerate, "channels": info.channels}
            hashes[str(audio.relative_to(ROOT))] = sha(audio)
            folder = ROOT / "results/complementary_evidence" / stratum / "predictions" / f"{recording}_{channel}"
            for method in ("reference", "joint_model", "projection_viterbi"):
                path = folder / f"{method}.csv"
                labels[channel, method] = read_intervals(path)
                hashes[str(path.relative_to(ROOT))] = sha(path)
        if labels["phone", "reference"] != labels["line", "reference"]:
            raise ValueError("Paired reference timelines differ")
        if abs(audio_sources["phone"]["duration_seconds"] - audio_sources["line"]["duration_seconds"]) > 1e-6:
            raise ValueError("Paired audio durations differ")
        duration = audio_sources["phone"]["duration_seconds"]
        total_seconds += duration
        cues, cue_buttons, reveal_rows = [], [], []
        for index, (start, end, label) in enumerate(labels["phone", "reference"], 1):
            centre = (start + end) / 2
            cue = {"recording": recording, "cue_id": f"{recording}_{index:02d}",
                   "start_seconds": max(start, centre - .75), "end_seconds": min(end, centre + .75)}
            cues.append(cue)
            blank_rows.append({key: cue.get(key, "") for key in FIELDS})
            cue_buttons.append(f'<button type="button" class="cue" data-cue="{cue["cue_id"]}">{index:02d} · {format_time(centre)}</button>')
            original_label = next((e.source_label for e in reversed(events) if e.time <= centre), "unscored")
            cells = [str(index), f"{start:.3f}–{end:.3f}", original_label, label,
                     at(labels["phone", "joint_model"], centre), at(labels["line", "joint_model"], centre),
                     at(labels["phone", "projection_viterbi"], centre), at(labels["line", "projection_viterbi"], centre)]
            reveal_rows.append("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in cells) + "</tr>")
        for path in (manifest_path, annotation_path):
            hashes[str(path.relative_to(ROOT))] = sha(path)
        details = {"recording": recording, "stratum": stratum, "audio": audio_sources,
                   "annotation": {"path": str(annotation_path.relative_to(ROOT)), "sha256": sha(annotation_path)},
                   "cues": cues, "reference_interval_count": len(cues)}
        records.append(details)
        payload.append({"recording": recording, "audio": audio_data, "cues": cues})
        headers = ("Cue", "Source interval (s)", "Original annotation", "Derived reference", "Joint phone", "Joint pickup", "Projection phone", "Projection pickup")
        source_html = "<br>".join(html.escape(f"{name}: {value['path']} · SHA-256 {value['sha256']}")
                                   for name, value in [("phone", audio_sources["phone"]), ("pickup", audio_sources["line"]),
                                                       ("annotation", details["annotation"])])
        cards.append(f'''<section class="card"><h2>{recording} · {format_time(duration)}</h2>
<div class="toolbar"><label>Audio channel <select id="channel-{recording}"><option value="phone">Phone</option><option value="line">Pickup</option></select></label>
<button id="full-{recording}" type="button">Play full track from here</button><button id="restart-{recording}" type="button">Play from start</button></div>
<audio id="audio-{recording}" controls preload="metadata"></audio>
<p class="subtle">Choose a numbered cue to hear up to 1.5 seconds around an interval centre. Channel switching keeps the same time.</p>
<div class="cues">{''.join(cue_buttons)}</div><p id="status-{recording}" class="status" aria-live="polite"></p>
<details id="reveal-{recording}"><summary>Reveal existing labels and source hashes after listening</summary>
<p class="subtle">These are saved annotations and model outputs, shown at each cue centre. They are not listening suggestions. This review does not change them.</p>
<div class="tablewrap"><table><thead><tr>{''.join('<th>'+x+'</th>' for x in headers)}</tr></thead><tbody>{''.join(reveal_rows)}</tbody></table></div>
<p class="hashes">{source_html}</p></details></section>''')
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Independent listening review</title><style>{STYLE}</style></head><body>
<h1>Independent listening review</h1><p>Four previously evaluated performances: {format_time(total_seconds)} for one pass through a single channel. Each has the full phone and pickup recordings.</p>
<p>Listen and record what you hear before revealing the existing labels. Uncertainty is a valid response. No human listening assessment has been recorded in this artifact.</p>
<p class="subtle">The eight original WAV files are embedded without resampling or normalization. Playback and notes stay in this local page.</p>
<section class="notes"><h2>Listening notes</h2><p id="selected-cue">Select a numbered cue below.</p>
<fieldset id="entry-fields" disabled style="border:0;padding:0;margin:0"><div class="fields"><label>Heard chord, if identifiable<input id="heard-chord" autocomplete="off"></label>
<label>Uncertain?<select id="uncertain"><option value="">Not recorded</option><option value="yes">Yes</option><option value="no">No</option></select></label></div>
<label>Comments<textarea id="comments"></textarea></label></fieldset><p id="note-status" class="subtle">Notes start blank. Download CSV to save your entries.</p>
<div class="toolbar"><button type="button" id="download-notes">Download notes CSV</button><a href="blank_review.csv" download>Blank CSV</a><a href="manifest.json">Review manifest</a></div></section>
{''.join(cards)}
<section class="card"><h2>Separate spectral evidence</h2><p>These analyses contain pitch and model information. Open them after recording an independent listening judgment.</p>
<p><a href="../diagnostic/anchor_spectral_audit/inspection.json">Three-case spectral audit</a> · <a href="../spectral_case/inspection.json">4028 spectral case</a></p>
<p class="subtle">Source: Klangio guitar strumming recordings, Sebastian Murgul, Johannes Schimper and Michael Heizmann. <a href="https://github.com/Klangio/guitar-strumming-transcription">Original repository</a>. This local review preserves the source annotations.</p></section>
<script type="application/json" id="review-data">{json.dumps({'recordings': payload, 'csv_fields': FIELDS}, separators=(',', ':')).replace('<', chr(92)+'u003c')}</script><script>{SCRIPT}</script></body></html>'''
    args.output.mkdir(parents=True)
    (args.output / "index.html").write_text(document)
    with (args.output / "blank_review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(blank_rows)
    save_json(args.output / "manifest.json", {
        "scope": "Human-review preparation only; all four selected performances were already evaluated.",
        "selection": "The four concentrated exposed failure performances, fixed before preparing this review.",
        "labels_hidden_by_default": True, "human_listening_performed": False, "annotations_changed": False,
        "audio_policy": "Complete original WAV bytes embedded as data URLs; no normalization, resampling or cropping.",
        "window_policy": "Every retained reference interval supplies a cue centred at its midpoint, at most 1.5 seconds and clipped inside that interval. Cue labels are hidden.",
        "total_single_channel_seconds": total_seconds, "audio_files": 8, "cue_count": len(blank_rows),
        "csv_policy": "All listening fields blank initially. The page exports user entries and records whether labels had been revealed before entry.",
        "recordings": records, "input_sha256": hashes, "script_sha256": sha(Path(__file__)),
        "html_sha256": sha(args.output / "index.html"), "blank_csv_sha256": sha(args.output / "blank_review.csv")})
    print(json.dumps({"output": str(args.output), "seconds_per_channel": total_seconds,
                      "audio_files": 8, "cues": len(blank_rows), "html_bytes": (args.output / "index.html").stat().st_size}))


if __name__ == "__main__":
    main()
