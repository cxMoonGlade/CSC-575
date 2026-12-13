"""Build an audio player from the completed controlled experiment."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import soundfile as sf

from .controlled import read_json, sha256, verify, verify_selection
from .diagnostic_player import _validated, load_intervals
from .run import ROOT, save_json
from .synthetic import synthesize


METHODS = {"long": "Long STFT", "projection": "Projection", "nnls": "NNLS"}
DECODERS = ("raw", "shared", "calibrated")


def build(study: Path, destination: Path | None = None) -> dict:
    """Render the fixed paired example and display its saved predictions."""
    study = Path(study).resolve()
    destination = Path(destination).resolve() if destination else study / "demo"
    completed = read_json(study / "completed.json")
    design, _, _ = verify(study)
    selection = verify_selection(study, design)
    for filename, key in (("selection.json", "selection_sha256"),
                          ("protocol.json", "protocol_sha256"),
                          ("confirmation_per_sequence.csv", "result_sha256")):
        if sha256(study / filename) != completed[key]:
            raise ValueError(f"Completed experiment changed: {filename}")
    records = {r["sequence"]: r for r in read_json(study / "manifest.json")}
    cases, provenance = {}, []
    destination.mkdir(parents=True, exist_ok=True)
    for seventh in (0, 1):
        name = f"b2_r00_o48_harmonic_a050_s{seventh}"
        record = records[name]
        if record["split"] != "confirmation":
            raise ValueError("The playback example must belong to confirmation")
        audio, reference, _ = synthesize(record, design)
        duration = len(audio) / design["sample_rate"]
        audio_path = destination / f"{name}.wav"
        sf.write(audio_path, audio, design["sample_rate"], subtype="FLOAT")
        tracks = {decoder: {} for decoder in DECODERS}
        hashes = {}
        for method in METHODS:
            folder = study / "example_tracks" / name / method
            if load_intervals(folder / "reference.csv") != reference:
                raise ValueError(f"Synthesized and saved references differ: {name}/{method}")
            hashes[f"{method}/reference.csv"] = sha256(folder / "reference.csv")
            for decoder in DECODERS:
                path = folder / f"{decoder}.csv"
                tracks[decoder][method] = _validated(load_intervals(path), duration)
                hashes[f"{method}/{decoder}.csv"] = sha256(path)
        cases[str(seventh)] = {
            "sequence": name, "duration": duration, "reference": reference,
            "predictions": tracks,
            "audio": "data:audio/wav;base64," + base64.b64encode(audio_path.read_bytes()).decode("ascii"),
        }
        provenance.append({
            "sequence": name, "condition": record, "audio_seconds": duration,
            "audio_file": audio_path.name, "audio_sha256": sha256(audio_path),
            "float32_samples_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
            "saved_track_sha256": hashes,
        })
    payload = json.dumps({"cases": cases, "methods": METHODS,
                          "penalties": selection["penalties"],
                          "shared_penalty": design["shared_penalty"]}, allow_nan=False).replace("<", "\\u003c")
    page = destination / "playback.html"
    page.write_text(_PAGE.replace("__PAYLOAD__", payload), encoding="utf-8")
    result = {
        "completed_study_sha256": sha256(study / "completed.json"),
        "generator_sha256": sha256(Path(__file__)),
        "html": page.name, "html_sha256": sha256(page), "examples": provenance,
        "audio": "Re-rendered from the frozen design as float32 WAV; no gain adjustment.",
        "predictions": "Saved confirmation intervals; no recognition or parameter selection rerun.",
    }
    save_json(destination / "provenance.json", result)
    return {"html": str(page), "examples": len(cases), "seconds_per_example": duration}


_PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Third strength and the seventh tone</title><style>
body{font:16px system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#182831;background:#fafbfc}
h1{font-size:1.7rem}p{line-height:1.5}.controls{display:flex;flex-wrap:wrap;gap:1rem;align-items:center;margin:1rem 0}
button,input,select{font:inherit}button{padding:.4rem .7rem;cursor:pointer}input{width:5rem}audio{width:100%}
svg{width:100%;background:white;cursor:crosshair}.note{color:#465767}#current{font-variant-numeric:tabular-nums}
#message{min-height:1.5em;color:#8a280f}.timeline{overflow-x:auto}#timeline{min-width:650px}
</style></head><body>
<h1>Third strength and the seventh tone</h1>
<p>Compare the same chord sequence with and without a seventh tone. The third has half the root's note RMS; the root and fifth have equal strength. The harmonic notes contain six partials. Both recordings last 8 seconds.</p>
<div class="controls"><label>Seventh tone <select id="seventh"><option value="0">Absent</option><option value="1" selected>Equal to the root</option></select></label>
<label>Decoder <select id="decoder"><option value="raw">Raw frame labels</option><option value="shared">Shared penalty (λ = 4)</option><option value="calibrated" selected>Calibrated on synthetic development</option></select></label></div>
<audio id="audio" controls preload="metadata"></audio><p id="current">0.00 / 8.00 s</p>
<p id="settings" class="note"></p>
<div class="timeline"><svg id="timeline" role="img" aria-label="Reference and three saved chord prediction tracks"></svg></div>
<div class="controls"><label>Start (s) <input id="start" type="number" value="0" min="0" max="8" step="0.01"></label>
<label>End (s) <input id="end" type="number" value="8" min="0" max="8" step="0.01"></label>
<button id="play-range">Play interval</button><button id="pause">Pause</button></div>
<p id="message" role="status"></p>
<p>Click the timeline to seek. Hover over a segment for its label and times. Darker colors indicate minor chords. Reference labels use the major/minor vocabulary, including when the audio contains a seventh.</p>
<p class="note">This paired example uses confirmation bank 2, tonic C and starting root MIDI 48. Predictions are saved experiment outputs. Changing the controls selects a recording or decoder; it does not rerun recognition.</p>
<script id="payload" type="application/json">__PAYLOAD__</script><script>
const data=JSON.parse(document.getElementById('payload').textContent),audio=document.getElementById('audio');
const seventh=document.getElementById('seventh'),decoder=document.getElementById('decoder'),svg=document.getElementById('timeline');
const width=1050,left=140,inner=890,rowHeight=46,ns='http://www.w3.org/2000/svg';
const roots=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
let current=data.cases['1'],cursor=null,clipEnd=null,frame=null;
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
 document.getElementById('settings').textContent=decoder.value==='raw'?'No temporal smoothing.':
 decoder.value==='shared'?`Switching penalty: λ = ${data.shared_penalty} for all three representations.`:
 'Development-selected penalties: '+Object.entries(data.methods).map(([key,name])=>`${name} λ = ${data.penalties[key]}`).join('; ')+'.';
 update();
}
function update(){
 if(clipEnd!==null&&audio.currentTime>=clipEnd){const stop=clipEnd;clipEnd=null;audio.pause();audio.currentTime=stop;}
 if(cursor){const x=left+audio.currentTime/current.duration*inner;cursor.setAttribute('x1',x);cursor.setAttribute('x2',x);}
 document.getElementById('current').textContent=`${audio.currentTime.toFixed(2)} / ${current.duration.toFixed(2)} s`;
}
function animate(){frame=null;update();if(!audio.paused)frame=requestAnimationFrame(animate);}
audio.addEventListener('play',()=>{if(frame===null)frame=requestAnimationFrame(animate);});
audio.addEventListener('pause',()=>{if(frame!==null)cancelAnimationFrame(frame);frame=null;update();});
audio.addEventListener('timeupdate',update);audio.addEventListener('seeked',update);
audio.addEventListener('error',()=>{document.getElementById('message').textContent='The browser could not decode this WAV file.';});
svg.onclick=event=>{const box=svg.getBoundingClientRect(),x=(event.clientX-box.left)/box.width*width;if(x<left||x>left+inner)return;clipEnd=null;audio.currentTime=(x-left)/inner*current.duration;update();};
seventh.onchange=()=>{clipEnd=null;audio.pause();current=data.cases[seventh.value];audio.src=current.audio;document.getElementById('message').textContent='';draw();};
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
    parser.add_argument("--study", type=Path, default=ROOT / "results/controlled_study")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.study, args.output), indent=2))


if __name__ == "__main__":
    main()
