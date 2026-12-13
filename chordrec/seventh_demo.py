"""Build a player for three prespecified examples from the seventh study."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import struct

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from .controlled import read_json, sha256
from .diagnostic_player import _validated, load_intervals
from .model import LABELS
from .run import ROOT, save_json
from .seventh_study import render, verified_selection, verify


DECODERS = ("raw", "shared", "calibrated")
METHODS = {"triad": "Triad (24)", "pooled": "Pooled (48)"}
CASES = (
    ("primary_b6_r00_o48_harmonic_a0.5_e0_root", "Triads",
     "Three notes per chord. The third has half the root's note RMS; the root and fifth have equal strength."),
    ("primary_b6_r00_o48_harmonic_a0.5_e1_root", "Added minor seventh",
     "The same paired sequence, with a minor seventh equal in note RMS to the root. The third remains at half strength."),
    ("sixth_b10_r00_o48_harmonic_a1_e1_root", "Major sixth",
     "Major-sixth chords from a separate source bank. Root, major third, fifth and sixth have equal note RMS."),
)


def _timestamp(value: str) -> int:
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())


def _matching_wav(audio, sample_rate, expected_hash, started, completed):
    """Reproduce the WAV bytes, including the original PEAK timestamp.

    SoundFile dates the PEAK chunk when writing a FLOAT WAV. Restore that
    metadata within the recorded run interval; the float32 samples stay fixed.
    A successful SHA256 match verifies the complete original file.
    """
    stream = io.BytesIO()
    sf.write(stream, audio, sample_rate, format="WAV", subtype="FLOAT")
    data = stream.getvalue()
    if hashlib.sha256(data).hexdigest() == expected_hash:
        return data, None
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Expected a little-endian RIFF WAV")
    offset, timestamp_offset = 12, None
    while offset + 8 <= len(data):
        chunk, size = struct.unpack_from("<4sI", data, offset)
        if chunk == b"PEAK" and size >= 8:
            timestamp_offset = offset + 12
            break
        offset += 8 + size + size % 2
    if timestamp_offset is None:
        raise ValueError("Re-rendered audio differs from the recorded WAV hash")
    first, last = _timestamp(started) - 2, _timestamp(completed) + 2
    if first < 0 or last < first:
        raise ValueError("Invalid recorded confirmation interval")
    prefix = hashlib.sha256(data[:timestamp_offset])
    suffix = memoryview(data)[timestamp_offset + 4:]
    for timestamp in range(first, last + 1):
        digest = prefix.copy()
        encoded = struct.pack("<I", timestamp)
        digest.update(encoded)
        digest.update(suffix)
        if digest.hexdigest() == expected_hash:
            return data[:timestamp_offset] + encoded + data[timestamp_offset + 4:], timestamp
    raise ValueError("Re-rendered audio does not match its recorded hash within the confirmation interval")


def _saved_track(path, duration):
    intervals = _validated(load_intervals(path), duration)
    if (not intervals or abs(intervals[0][0]) > 1e-8 or abs(intervals[-1][1] - duration) > 1e-8
            or any(abs(left[1] - right[0]) > 1e-8 for left, right in zip(intervals, intervals[1:]))
            or any(label not in LABELS for _, _, label in intervals)):
        raise ValueError(f"Saved track must cover the audio with existing labels: {path}")
    return intervals


def build(study: Path, destination: Path | None = None) -> dict:
    """Verify the completed study, then embed saved labels and matching audio."""
    study = Path(study).resolve()
    destination = Path(destination).resolve() if destination else study / "demo"
    completed = read_json(study / "completed.json")
    completed_hash = sha256(study / "completed.json")
    design, _, _ = verify(study)
    selection = verified_selection(study, design)
    for filename, key in (("selection.json", "selection_sha256"),
                          ("protocol.json", "protocol_sha256"),
                          ("per_sequence.csv", "results_sha256")):
        if sha256(study / filename) != completed[key]:
            raise ValueError(f"Completed study changed: {filename}")
    started = read_json(study / "confirmation_started.json")
    if started["selection_sha256"] != completed["selection_sha256"]:
        raise ValueError("Confirmation started with a different selection")
    records_list = read_json(study / "manifest.json")
    records = {record["sequence"]: record for record in records_list}
    costs_list = read_json(study / "costs.json")["sequences"]
    costs = {row["sequence"]: row for row in costs_list}
    if (len(records) != len(records_list) or len(costs) != len(costs_list)
            or set(costs) != set(records) or len(records) != completed["records"]):
        raise ValueError("Manifest and completed cost records do not identify the same sequences")
    cases, provenance, wave_files = {}, [], {}
    for name, title, description in CASES:
        record = records[name]
        if record["split"] != "confirmation":
            raise ValueError("The fixed demonstration cases must belong to confirmation")
        with threadpool_limits(limits=1):
            audio, reference = render(record, design)
        duration = len(audio) / design["sample_rate"]
        if duration != 8.:
            raise ValueError("The fixed demonstration cases must each last eight seconds")
        audio_bytes, restored_timestamp = _matching_wav(
            audio, design["sample_rate"], costs[name]["audio_sha256"],
            started["started_at_utc"], completed["completed_at_utc"],
        )
        decoded, decoded_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if decoded_rate != design["sample_rate"] or not np.array_equal(decoded, audio):
            raise ValueError(f"WAV samples differ from the frozen renderer: {name}")
        folder = study / "examples" / name
        if _saved_track(folder / "reference.csv", duration) != reference:
            raise ValueError(f"Rendered and saved references differ: {name}")
        tracks = {decoder: {} for decoder in DECODERS}
        hashes = {"reference.csv": sha256(folder / "reference.csv")}
        for decoder in DECODERS:
            for mode in METHODS:
                path = folder / f"{mode}_{decoder}.csv"
                tracks[decoder][mode] = _saved_track(path, duration)
                hashes[path.name] = sha256(path)
        cases[name] = dict(sequence=name, title=title, description=description, duration=duration,
                           reference=reference, predictions=tracks,
                           audio="data:audio/wav;base64," + base64.b64encode(audio_bytes).decode("ascii"))
        wave_files[f"{name}.wav"] = audio_bytes
        provenance.append(dict(sequence=name, condition=record, audio_file=f"{name}.wav",
                               audio_sha256=hashlib.sha256(audio_bytes).hexdigest(),
                               recorded_audio_sha256=costs[name]["audio_sha256"],
                               restored_peak_timestamp=restored_timestamp,
                               decoded_samples_match_renderer=True,
                               float32_samples_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
                               saved_track_sha256=hashes))
    verify(study)
    if sha256(study / "completed.json") != completed_hash:
        raise ValueError("The completion record changed while building the player")
    payload = json.dumps(dict(cases=cases, methods=METHODS, penalties=selection["penalties"],
                              shared_penalty=design["shared_penalty"]), allow_nan=False).replace("<", "\\u003c")
    destination.mkdir(parents=True, exist_ok=True)
    for filename, data in wave_files.items():
        (destination / filename).write_bytes(data)
    page = destination / "playback.html"
    page.write_text(_PAGE.replace("__PAYLOAD__", payload), encoding="utf-8")
    save_json(destination / "provenance.json", dict(
        completed_study_sha256=completed_hash, selection_sha256=completed["selection_sha256"],
        protocol_sha256=completed["protocol_sha256"], results_sha256=completed["results_sha256"],
        costs_sha256=sha256(study / "costs.json"), generator_sha256=sha256(Path(__file__)),
        html=page.name, html_sha256=sha256(page), examples=provenance,
        audio="Frozen synthesis, unchanged float32 samples; WAV PEAK timestamps restored when needed to match recorded file hashes.",
        predictions="Saved confirmation intervals for three cases fixed before inspecting results.",
    ))
    return dict(html=str(page), examples=len(cases), seconds_per_example=8.)


_PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Synthetic chord examples</title><style>
body{font:16px system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#182831;background:#fafbfc}
h1{font-size:1.7rem}p{line-height:1.5}.controls{display:flex;flex-wrap:wrap;gap:1rem;align-items:center;margin:1rem 0}
button,input,select{font:inherit}button{padding:.4rem .7rem;cursor:pointer}input{width:5rem}audio{width:100%}
svg{width:100%;background:white;cursor:crosshair}.note{color:#465767}#current{font-variant-numeric:tabular-nums}
#message{min-height:1.5em;color:#8a280f}.timeline{overflow-x:auto}#timeline{min-width:650px}
</style></head><body>
<h1>Synthetic chord examples</h1>
<p>Listen to three fixed eight-second examples: triads, added minor sevenths, and major-sixth chords. Each uses harmonic notes with six partials. The timelines compare the reference with two recognizers using the same note-projection features.</p>
<div class="controls"><label>Audio example <select id="case"></select></label>
<label>Decoder <select id="decoder"><option value="raw">Raw frame labels</option><option value="shared">Shared penalty (λ = 4)</option><option value="calibrated" selected>Calibrated on synthetic development</option></select></label></div>
<p id="condition"></p><audio id="audio" controls preload="metadata"></audio><p id="current">0.00 / 8.00 s</p>
<p id="settings" class="note"></p>
<div class="timeline"><svg id="timeline" role="img" tabindex="0" aria-label="Reference, Triad and Pooled chord tracks; click to seek or use arrow keys"></svg></div>
<div class="controls"><label>Start (s) <input id="start" type="number" value="0" min="0" max="8" step="0.01"></label>
<label>End (s) <input id="end" type="number" value="8" min="0" max="8" step="0.01"></label>
<button id="play-range">Play interval</button><button id="pause">Pause</button></div>
<p id="message" role="status"></p>
<p>Click the timeline to seek. Hover over a segment for its label and times. Darker colors indicate minor chords. Triad uses 24 major/minor templates; Pooled uses 48 triad and seventh templates, taking the larger matching score before decoding. Both return major/minor labels.</p>
<p class="note">These synthetic cases were fixed before inspecting results. The first two share source bank 6, starting root C3 (MIDI 48) and component waveforms; the sixth example uses bank 10. Labels come from the completed study. These examples illustrate behavior within this synthesis design.</p>
<script id="payload" type="application/json">__PAYLOAD__</script><script>
const data=JSON.parse(document.getElementById('payload').textContent),audio=document.getElementById('audio');
const choice=document.getElementById('case'),decoder=document.getElementById('decoder'),svg=document.getElementById('timeline');
const width=1050,left=150,inner=880,rowHeight=46,ns='http://www.w3.org/2000/svg';
const roots=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
for(const[key,value]of Object.entries(data.cases)){const option=document.createElement('option');option.value=key;option.textContent=value.title;choice.appendChild(option);}
let current=data.cases[choice.value],cursor=null,clipEnd=null,frame=null;
function element(tag,attrs,text){const e=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;svg.appendChild(e);return e;}
function color(label){if(label==='N')return'#ddd';const root=roots.indexOf(label.split(':')[0]);return`hsl(${root*30} 48% ${label.endsWith(':min')?68:83}%)`;}
function draw(){
 svg.replaceChildren();const tracks=[['Reference',current.reference],...Object.entries(data.methods).map(([key,name])=>[name,current.predictions[decoder.value][key]])];
 svg.setAttribute('viewBox',`0 0 ${width} ${tracks.length*rowHeight+35}`);
 tracks.forEach(([name,intervals],i)=>{element('text',{x:3,y:i*rowHeight+28,'font-size':15},name);
 intervals.forEach(([a,b,label])=>{const x=left+a/current.duration*inner,w=(b-a)/current.duration*inner;
 const rect=element('rect',{x,y:i*rowHeight+6,width:w,height:34,fill:color(label),stroke:'#84929b','stroke-width':.5});
 const title=document.createElementNS(ns,'title');title.textContent=`${label}: ${a.toFixed(3)}–${b.toFixed(3)} s`;rect.appendChild(title);
 if(w>label.length*7+6)element('text',{x:x+w/2,y:i*rowHeight+28,'text-anchor':'middle','font-size':12},label);
 });});
 for(let i=0;i<=8;i++)element('text',{x:left+i/8*inner,y:tracks.length*rowHeight+25,'text-anchor':'middle','font-size':12},`${i} s`);
 cursor=element('line',{y1:0,y2:tracks.length*rowHeight,stroke:'#141b22','stroke-width':2});
 document.getElementById('condition').textContent=current.description;
 document.getElementById('settings').textContent=decoder.value==='raw'?'No temporal smoothing.':
 decoder.value==='shared'?`Switching penalty: λ = ${data.shared_penalty} for both template sets.`:
 'Development-selected penalties: '+Object.entries(data.methods).map(([key,name])=>`${name} λ = ${data.penalties[key]}`).join('; ')+'.';
 update();
}
function update(){
 if(clipEnd!==null&&audio.currentTime>=clipEnd){const stop=clipEnd;clipEnd=null;audio.pause();audio.currentTime=stop;}
 if(cursor){const x=left+audio.currentTime/current.duration*inner;cursor.setAttribute('x1',x);cursor.setAttribute('x2',x);}
 document.getElementById('current').textContent=`${audio.currentTime.toFixed(2)} / ${current.duration.toFixed(2)} s`;
}
function animate(){frame=null;update();if(!audio.paused)frame=requestAnimationFrame(animate);}
function seek(time){clipEnd=null;audio.currentTime=Math.max(0,Math.min(current.duration,time));update();}
audio.addEventListener('play',()=>{if(frame===null)frame=requestAnimationFrame(animate);});
audio.addEventListener('pause',()=>{if(frame!==null)cancelAnimationFrame(frame);frame=null;update();});
audio.addEventListener('timeupdate',update);audio.addEventListener('seeked',update);
audio.addEventListener('error',()=>{document.getElementById('message').textContent='The browser could not decode this WAV file.';});
svg.onclick=event=>{const box=svg.getBoundingClientRect(),x=(event.clientX-box.left)/box.width*width;if(x>=left&&x<=left+inner)seek((x-left)/inner*current.duration);};
svg.onkeydown=event=>{if(event.key==='ArrowLeft'||event.key==='ArrowRight'){event.preventDefault();seek(audio.currentTime+(event.key==='ArrowLeft'?-.1:.1));}};
choice.onchange=()=>{clipEnd=null;audio.pause();current=data.cases[choice.value];audio.src=current.audio;document.getElementById('message').textContent='';draw();};
decoder.onchange=draw;
document.getElementById('play-range').onclick=async()=>{const a=Number(document.getElementById('start').value),b=Number(document.getElementById('end').value),message=document.getElementById('message');
 if(!Number.isFinite(a)||!Number.isFinite(b)||a<0||b<=a||b>current.duration){message.textContent='Choose a start and end inside the recording.';return;}
 message.textContent='';clipEnd=null;audio.pause();audio.currentTime=a;clipEnd=b;
 try{await audio.play();}catch(error){clipEnd=null;message.textContent=`Playback failed: ${error.message}`;}};
document.getElementById('pause').onclick=()=>{clipEnd=null;audio.pause();};
audio.src=current.audio;draw();
</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/seventh_extension")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.study, args.output), indent=2))


if __name__ == "__main__":
    main()
