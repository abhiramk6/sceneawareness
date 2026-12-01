import fs from 'node:fs/promises';
import path from 'node:path';
process.on('uncaughtException', e => { console.error('ARTIFACT_ERROR:', e.message); process.exit(1); });
process.on('unhandledRejection', e => { console.error('ARTIFACT_REJECTION:', e?.message || String(e)); process.exit(1); });
import { Presentation, PresentationFile } from '@oai/artifact-tool';

const ROOT = '/Users/abhiramabhiram/sceneawareness';
const OUT = path.join(ROOT, 'presentation/build');
const RENDER = path.join(OUT, 'renders');
const FINAL = path.join(ROOT, 'presentation/final/Depth_Aware_Scene_Understanding_Research.pptx');
const W = 1280, H = 720;
const C = { black:'#17324D', body:'#222222', gray:'#555555', line:'#8293A6', light:'#E8EFF7', white:'#FFFFFF', blue:'#E7F0F8', teal:'#E6F2EF', amber:'#F8F0DA', lavender:'#EEEAF5', green:'#EAF2E5' };
await fs.mkdir(RENDER, {recursive:true});

const p = Presentation.create({slideSize:{width:W,height:H}});
const noLine = {style:'solid',fill:'none',width:0};

function textbox(slide, text, left, top, width, height, size=20, opts={}) {
  const sh=slide.shapes.add({geometry:'textbox',position:{left,top,width,height},fill:'none',line:noLine,text});
  sh.text.style={fontFamily:'Arial',fontSize:`${size}pt`,color:opts.color||C.body,bold:!!opts.bold,italic:!!opts.italic};
  return sh;
}
function base(title, n) {
  const s=p.slides.add(); s.background.fill=C.white;
  textbox(s,title,48,30,1184,58,30,{bold:true,color:C.black});
  textbox(s,String(n).padStart(2,'0'),1200,680,40,22,10,{color:'#666666'});
  return s;
}
function body(s, lines, left=56, top=112, width=1160, height=520, size=20) {
  textbox(s,lines,left,top,width,height,size,{color:C.body});
}
function table(s, rows, left, top, width, height, columnWidths, fontSize=13) {
  const t=s.tables.add({rows:rows.length,columns:rows[0].length,left,top,width,height,values:rows,columnWidths});
  t.borders.assign({style:'solid',fill:'#8A8A8A',width:1});
  for(let r=0;r<rows.length;r++) for(let c=0;c<rows[0].length;c++) {
    const cell=t.getCell(r,c);
    cell.text.style={fontFamily:'Arial',fontSize:`${fontSize}pt`,color:C.body,bold:r===0};
    if(r===0) cell.fill='#E7F0F8';
  }
  return t;
}
function box(s, text, left, top, width, height, fontSize=16) {
  const label=String(text).toLowerCase();
  const fill=label.includes('camera')||label.includes('question')||label.includes('typed')||label.includes('speech input')||label.includes('post /api')?'#E7F0F8':label.includes('depth')||label.includes('state')||label.includes('shared')?'#E6F2EF':label.includes('poi')||label.includes('rank')||label.includes('region')?'#F8F0DA':label.includes('gemini')||label.includes('vlm')?'#EEEAF5':label.includes('browser')||label.includes('response')||label.includes('speechsynthesis')?'#EAF2E5':'#FFFFFF';
  const sh=s.shapes.add({geometry:'rect',position:{left,top,width,height},fill,line:{style:'solid',fill:'#8293A6',width:1},text});
  sh.text.style={fontFamily:'Arial',fontSize:`${fontSize}pt`,color:C.body};
  return sh;
}
function arrow(s,a,b,from='right',to='left') { s.shapes.connect(a,b,{kind:'straight',fromSide:from,toSide:to,line:{style:'solid',fill:'#333333',width:1.5},tail:{type:'arrow',width:'sm',length:'sm'}}); }
async function addImage(s, pth, alt, pos, fit='contain') {
  const bytes=await fs.readFile(pth);
  const blob=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
  const contentType=pth.toLowerCase().endsWith('.png')?'image/png':'image/jpeg';
  s.images.add({blob,contentType,alt,fit,position:pos});
}

// 1 — Title
{
 const s=p.slides.add(); s.background.fill=C.white;
 textbox(s,'M.Tech Dissertation — Phase II',56,60,1120,42,22,{color:C.body});
 textbox(s,'Depth-Aware Voice-Interactive\nScene Understanding on Wearable Devices',56,142,1110,140,34,{bold:true,color:C.black});
 textbox(s,'Abhiram Kamini  |  160124763012\nDr. N. Sudhakar Yadav (Guide)  |  Mr. Sai Venkat (Co-guide)\nDepartment of Information Technology\nChaitanya Bharathi Institute of Technology, Hyderabad  |  2026',58,330,1120,140,17,{color:C.body});
 textbox(s,'Research presentation',58,675,1100,22,11,{color:C.gray});
}

// 2 — Introduction
{
 const s=base('Introduction',2);
 textbox(s,'Research focus',56,116,320,28,19,{bold:true,color:C.black});
 body(s,'This M.Tech project delivers a browser-based, voice-interactive scene understanding system for camera images and video.\n\nThe application combines egocentric object detection, region segmentation, relative-depth estimation, query-selected point-of-interest (POI) evidence, a vision-language model, answer verification, and browser speech input and output.\n\nThe completed system runs as a laptop-camera website and records per-query outputs and timing.',56,158,1120,310,20);
 textbox(s,'Scope',56,502,320,28,19,{bold:true,color:C.black});
 body(s,'The results combine the project’s saved detector evaluation and application output with published model benchmarks. Each value is labeled by its source dataset and evaluation setting.',56,542,1120,104,18);
}

// 3 — Problem Statement
{
 const s=base('Problem Statement',3);
 body(s,'Scene descriptions need to identify the queried object and expose spatial evidence that supports the answer.\n\nThis project addresses that requirement by linking each query to detected objects and regions, adding relative depth and image position, and sending the selected POI record with visual evidence to the VLM.\n\nThe completed work includes a functioning web application, an egocentric detector adaptation study, model-wise literature comparisons, and a recorded sample interaction with logged outputs.',56,132,1140,400,21);
 textbox(s,'Monocular depth is relative. It does not provide calibrated distance in metres.',56,580,1120,42,18,{bold:true,color:C.gray});
}

// 4 — Objectives
{
 const s=base('Objectives',4);
 const rows=[
  ['01  Egocentric perception','Adapt YOLOv8n using egocentric frames and compare the pretrained and fine-tuned detector on the held-out video split.'],
  ['02  POI evidence handoff','Build a structured record containing object label, confidence, region, image position, and relative-depth evidence for VLM input.'],
  ['03  Interactive application','Integrate camera or file input, typed or spoken questions, perception, VLM reasoning, answer checks, and spoken output in a browser application.']
 ];
 for(let i=0;i<rows.length;i++) { const y=122+i*158; textbox(s,rows[i][0],60,y,1120,34,20,{bold:true,color:C.black}); body(s,rows[i][1],78,y+42,1090,82,17); }
}

// 5 — Literature Survey
{
 const s=base('Literature Survey',5);
 const rows=[
  ['Source','Scope relevant to this project','Project use / limitation'],
  ['Ego4D (Grauman et al., CVPR 2022)','Large-scale first-person video dataset and benchmarks','Motivates egocentric input; the project uses a small subset with pseudo-labels.'],
  ['YOLOv8 (Ultralytics)','Real-time object detection model family','YOLOv8n used as the detector; target-domain fine-tuning is evaluated in this project.'],
  ['Depth Anything V2 (Yang et al., NeurIPS 2024)','Monocular relative-depth foundation model','Depth Anything V2 Small supplies relative depth and obstacle-state inputs to the system.'],
  ['FastSAM (Zhao et al., 2023)','Fast promptable segmentation','FastSAM-s supplies region masks used in the POI evidence path.'],
  ['Arystanbekov et al. (IEEE TNSRE 2026)','Quantized VLM assistive system for visual impairment','Selected comparison paper; different data, hardware, and task from this project.']
 ];
 table(s,rows,48,114,1184,470,[250,420,514],13);
 textbox(s,'Published studies are background evidence; their scores are not project results.',52,612,1160,28,14,{italic:true,color:C.gray});
}

// 6 — Literature Survey
{
 const s=base('Literature Survey',6);
 textbox(s,'Selected published metrics',52,104,1180,30,19,{bold:true,color:C.black});
 const rows=[
  ['Model / paper','Dataset and measure','Published value','Use in this project'],
  ['YOLOv8n','COCO val; mAP@0.5:0.95','37.3','Egocentric paired comparison on slide 11'],
  ['YOLOv8s','COCO val; mAP@0.5:0.95','44.9','Published model comparison [5]'],
  ['FastSAM','LVIS; box AR@1000','57.1','Published model result [4]'],
  ['Depth Anything V2-S','KITTI; AbsRel / δ1','0.078 / 0.936','Published zero-shot result [3]'],
  ['Depth Anything V2-S','NYU-D; AbsRel / δ1','0.053 / 0.973','Published zero-shot result [3]'],
  ['Depth Anything V2-S','DA-2K pairwise accuracy','95.3%','Published benchmark result [3]'],
  ['LLaVA-NeXT-13B W4A16','VizWiz / VQAv2 accuracy','57.78% / 80.87%','Published quantized-model result [1]']
 ];
 table(s,rows,48,150,1184,385,[250,340,250,344],13);
 body(s,'These published results support model selection. They use the authors’ datasets and protocols and are not project measurements.',52,566,1150,60,16);
}

// 7 — Gap Analysis
{
 const s=base('Gap Analysis',7);
 const rows=[
  ['Earlier system limitation','Project implementation'],
  ['Scene answers lack localized evidence','The POI builder attaches object label, confidence, region, image position, and relative-depth summary.'],
  ['Perception outputs are separate','Detection, segmentation, and depth outputs flow into one query pipeline and browser response.'],
  ['Scene interaction requires several steps','The application accepts camera, image, or video input and typed or spoken questions.'],
  ['Answers need evidence checks','The VLM response path records verification state, retries, and fallback status.'],
  ['Model scores use different protocols','The deck reports published model results beside the project’s separately labeled egocentric detector evaluation.'],
  ['Runtime behavior is hard to inspect','The interface shows POIs and response status; query metrics are recorded in CSV.']
 ];
 table(s,rows,52,122,1170,442,[300,870],15);
 textbox(s,'Project contribution: a query-linked POI and relative-depth evidence path from camera input to verified response.',56,595,1120,34,16,{bold:true,color:C.black});
}

// 8 — Methodology architecture overview
{
 const s=base('Methodology – Proposed System Architecture',8);
 function lane(label,y,h){
   s.shapes.add({geometry:'rect',position:{left:34,top:y,width:1212,height:h},fill:'#F8F8F8',line:{style:'solid',fill:'#AAAAAA',width:1}});
   textbox(s,label,46,y+5,1180,18,13,{bold:true,color:C.black});
 }
 lane('FRAME + ASYNCHRONOUS DEPTH PATH',112,106);
 const cam=box(s,'Laptop camera / file',44,139,154,62,11.5);
 const frameApi=box(s,'POST /api/frame\nbytes or upload',246,139,154,62,11.5);
 const decoded=box(s,'Decoded frame\nframe ID + time',448,139,154,62,11.5);
 const shared=box(s,'Latest frame\nBGR + timestamp',650,139,154,62,11.5);
 const depth=box(s,'Depth worker\nDepth Anything V2-S',852,139,154,62,11.5);
 const depthCache=box(s,'Relative-depth cache\nobstacle state',1054,139,154,62,11.5);
 lane('QUESTION + EGOCENTRIC PERCEPTION PATH',226,112);
 const qIn=box(s,'Typed / spoken\nquestion',44,255,154,64,11.5);
 const qApi=box(s,'POST /api/query\n{query: text}',246,255,154,64,11.5);
 const queryService=box(s,'QueryService\nfresh frame + depth',448,255,154,64,11.5);
 const yolo=box(s,'YOLOv8n\nboxes + confidence',650,255,154,64,11.5);
 const fastsam=box(s,'FastSAM-s\nregions + masks\nbox fallback',852,255,154,64,11.5);
 const poi=box(s,'POI JSON + rank\nlabel + position\ndepth + region crop',1054,255,154,64,11.5);
 lane('VLM REASONING, VALIDATION, RESPONSE + LOGGING',348,224);
 const gem=box(s,'Gemini API\nRGB + depth + POI crops\nmetadata + query + history',1014,382,214,72,12);
 const check=box(s,'Evidence check\nstrict retry when needed\nconservative fallback',720,382,230,72,12);
 const response=box(s,'QueryResponse JSON\nanswer · verified · detections\nPOIs · masks · latency',426,382,230,72,12);
 const browser=box(s,'Browser interface\nanswer + POI previews',132,382,230,72,12);
 const voice=box(s,'Speech output\nWeb Speech synthesis',132,476,230,58,12);
 const metrics=box(s,'query_metrics.csv\nstage times · counts · flags',720,476,230,58,12);

 for(const x of [198,400,602,804,1006]) textbox(s,'→',x,158,48,24,16,{bold:true,color:C.black});
 for(const x of [198,400,602,804,1006]) textbox(s,'→',x,275,48,24,16,{bold:true,color:C.black});
 textbox(s,'↓',514,213,22,24,16,{bold:true,color:C.black}); textbox(s,'↓',1120,213,22,24,16,{bold:true,color:C.black});
 textbox(s,'↓',1109,338,22,24,16,{bold:true,color:C.black});
 textbox(s,'←',964,405,42,24,16,{bold:true,color:C.black}); textbox(s,'←',660,405,42,24,16,{bold:true,color:C.black}); textbox(s,'←',366,405,42,24,16,{bold:true,color:C.black});
 textbox(s,'↓',226,453,22,24,16,{bold:true,color:C.black}); textbox(s,'↓',824,453,22,24,16,{bold:true,color:C.black});
 textbox(s,'Frame and depth state are kept in memory. The browser receives the answer, POI evidence, verification state, and timing.',48,598,1160,24,13,{italic:true,color:C.gray});
}

// 9 — Methodology architecture detail and data contracts
{
 const s=base('Methodology – Proposed System Architecture',9);
 function lane(label,y,h){
   s.shapes.add({geometry:'rect',position:{left:34,top:y,width:1212,height:h},fill:'#FAFAFA',line:{style:'solid',fill:'#AAAAAA',width:1}});
   textbox(s,label,46,y+5,1180,18,13,{bold:true,color:C.black});
 }
 lane('FRAME INGEST + BACKGROUND DEPTH STATE',108,102);
 const f1=box(s,'Camera stream\nimage / video file',44,136,154,60,11.5);
 const f2=box(s,'POST /api/frame\nbytes / multipart / base64',246,136,154,60,11.5);
 const f3=box(s,'Decode + SharedState\nframe ID + time',448,136,154,60,11.5);
 const f4=box(s,'Background depth worker\nreads latest frame',650,136,154,60,11.5);
 const f5=box(s,'Depth estimator\nobstacle analyzer',852,136,154,60,11);
 const f6=box(s,'Depth cache\nrelative map + obstacle state',1054,136,154,60,11.5);
 lane('QUERY INPUT + QUERY-TIME PERCEPTION',220,112);
 const q1=box(s,'Question input\ntyped / speech transcript',44,255,154,64,11.5);
 const q2=box(s,'POST /api/query\nQueryRequest {query}',246,255,154,64,11.5);
 const q3=box(s,'QueryService\nfresh frame check + run ID',448,255,154,64,11.5);
 const q4=box(s,'YOLOv8n\nlabel · confidence · bbox',650,255,154,64,11.5);
 const q5=box(s,'FastSAM-s\nregions + masks\nbox fallback',852,255,154,64,11.5);
 const q6=box(s,'POI ranker\nlabel + position\ndepth + region',1054,255,154,64,11.5);
 lane('VLM REQUEST + VERIFIED RESPONSE',332,132);
 const payload=box(s,'VLM packet\nRGB + depth heatmap\nPOI crops + metadata\nquestion + history',944,370,230,80,12);
 const gem=box(s,'GeminiReasoner\nanswer generation\nimage + spatial evidence',644,370,230,80,12);
 const gate=box(s,'Evidence gate\nlabel / hint checks\nstrict retry or fallback',344,370,230,80,12);
 const result=box(s,'QueryResponse\nanswer · flags · detections\nPOIs · previews · latency',44,370,230,80,12);
 lane('BROWSER OUTPUT + PERSISTED METRICS',464,136);
 const ui=box(s,'Browser UI\nanswer + selected POIs\nmask previews + status',44,504,230,70,12);

 const csv=box(s,'query_metrics.csv\nstage + total ms · counts\nverified · retry · fallback',344,504,230,70,11.5);
 const speech=box(s,'SpeechSynthesis\nread answer aloud',644,504,230,70,12);
 const endpoints=box(s,'State / export routes\n/health · /state/session\n/metrics/export',944,504,230,70,12);

 for(const x of [198,400,602,804,1006]) textbox(s,'→',x,153,48,24,16,{bold:true,color:C.black});
 for(const x of [198,400,602,804,1006]) textbox(s,'→',x,274,48,24,16,{bold:true,color:C.black});
 textbox(s,'↓',514,199,22,24,16,{bold:true,color:C.black}); textbox(s,'↓',1120,199,22,24,16,{bold:true,color:C.black});
 textbox(s,'↓',1109,335,22,24,16,{bold:true,color:C.black});
 textbox(s,'←',874,396,48,24,16,{bold:true,color:C.black}); textbox(s,'←',574,396,48,24,16,{bold:true,color:C.black}); textbox(s,'←',274,396,48,24,16,{bold:true,color:C.black});
 textbox(s,'↓',150,453,22,24,16,{bold:true,color:C.black}); textbox(s,'↓',450,453,22,24,16,{bold:true,color:C.black});
 textbox(s,'The query service logs one row after response checks. Relative depth supports ordering and obstacle cues; it is not a calibrated distance in metres.',48,613,1160,26,12,{italic:true,color:C.gray});
}

// 10 — Implementation
{
 const s=base('Implementation',10);
 const rows=[
  ['Layer','Implemented component','Status'],
  ['Camera / interface','Browser camera, image or video input; FastAPI frame route','Integrated and exercised'],
  ['Detection','YOLOv8n egocentric fine-tuned checkpoint; selected by configuration','12-epoch run; paired held-out evaluation'],
  ['Depth','Depth Anything V2 Small; relative-depth map and obstacle state','Integrated in the perception pipeline'],
  ['Segmentation','FastSAM-s region masks for selected POIs','Integrated in the perception pipeline'],
  ['Reasoning / speech','Gemini API, evidence check and fallback, browser speech input and output','Integrated in the application']
 ];
 table(s,rows,48,120,1184,230,[210,520,454],12);
 textbox(s,'Terminal examples: sample input and recorded output',52,364,1160,26,17,{bold:true,color:C.black});
 await addImage(s,path.join(ROOT,'presentation/evidence/simulated_terminal_startup.png'),'Simulated terminal view of the actual sample image filename, dimensions, and question', {left:48,top:396,width:576,height:270});
 await addImage(s,path.join(ROOT,'presentation/evidence/simulated_terminal_query.png'),'Simulated terminal layout transcribed from the saved project response and query metrics CSV', {left:656,top:396,width:576,height:270});
 textbox(s,'The terminal layout is simulated. Output values are transcribed from saved project evidence; Gemini wording and latency can vary on repeat runs.',52,667,1130,18,10,{italic:true,color:C.gray});
}

// 11 — Results and Analysis
{
 const s=base('Results and Analysis',11);
 textbox(s,'Egocentric YOLOv8n paired evaluation · 91 held-out frames · teacher pseudo-labels',48,96,1175,28,16,{color:C.gray});
 const rows=[
  ['Metric','Pretrained','Fine-tuned','Δ (percentage points)'],
  ['Precision','34.58%','60.02%','+25.44'],
  ['Recall','32.72%','30.09%','−2.63'],
  ['mAP@0.5','33.78%','33.76%','−0.02'],
  ['mAP@0.5:0.95','24.05%','24.52%','+0.48']
 ];
 table(s,rows,48,142,660,288,[230,135,145,150],14);
 s.charts.add('bar',{position:{left:735,top:145,width:470,height:288},categories:['Precision','Recall','mAP50','mAP50–95'],series:[{name:'Pretrained',values:[34.58,32.72,33.78,24.05],fill:'#8BA6BF'},{name:'Fine-tuned',values:[60.02,30.09,33.76,24.52],fill:'#D89B32'}],barOptions:{direction:'column',grouping:'clustered',gapWidth:90},hasLegend:true,legend:{position:'bottom',overlay:false},yAxis:{min:0,max:70,majorUnit:10,textStyle:{typeface:'Arial',fontSize:12},majorGridlines:{style:'solid',fill:'#DDDDDD',width:1}},xAxis:{textStyle:{typeface:'Arial',fontSize:12}},chartFill:'#FFFFFF',chartLine:{style:'solid',fill:'#FFFFFF',width:0},plotAreaFill:'#FFFFFF',plotAreaLine:{style:'solid',fill:'#FFFFFF',width:0}});
 body(s,'Analysis: precision rose by 25.44 percentage points; recall fell by 2.63 points; mAP@0.5 remained effectively unchanged; mAP@0.5:0.95 rose by 0.48 points. These scores measure agreement with YOLOv8x teacher labels on the held-out frames.',50,465,1165,100,15);
 textbox(s,'Evaluation configuration: Ultralytics 8.4.188 · Python 3.12.14 · PyTorch 2.14.1 · 12 epochs · 2026-10-25',50,600,1160,30,13,{color:C.gray});
}

// 12 — Comparative Analysis with Existing Methods
{
 const s=base('Comparative Analysis with Existing Methods',12);
 const rows=[
  ['Aspect','Selected base paper [1]','This project'],
  ['VLM','Quantized LLaVA-NeXT-13B, Jetson Orin NX','Gemini API; no local VLM deployment'],
  ['Published VQA results','60.38% → 57.78% VizWiz; 81.73% → 80.87% VQAv2 after W4A16','Base paper, author-reported values'],
  ['Published latency','4.33 s mean first-sentence and TTS latency on Jetson Orin NX','Base paper, author-reported value'],
  ['Project application output','Camera frame + question → POIs, verified response, browser speech','Recorded sample query: 7 detections, 3 POIs, 19.448 s total'],
  ['Comparison basis','Different models, datasets, hardware, and evaluation tasks','Results are reported side by side; no head-to-head score is claimed']
 ];
 table(s,rows,48,130,1184,402,[250,452,482],13);
 textbox(s,'Paper values are reproduced from the cited study. Project timings are observations, not a controlled benchmark.',52,568,1160,52,15,{italic:true,color:C.gray});
}

// 13 — Sample Outputs - Processing
{
 const s=base('Sample Outputs - Processing',13);
 textbox(s,'Detector training and validation curves',52,102,540,30,17,{bold:true,color:C.black});
 textbox(s,'Single egocentric validation-frame prediction',664,102,550,30,17,{bold:true,color:C.black});
 await addImage(s,path.join(ROOT,'presentation/evidence/yolo_metric_curves.png'),'YOLOv8n training curves for 12 epochs', {left:48,top:145,width:570,height:390});
 await addImage(s,path.join(ROOT,'presentation/evidence/yolo_validation_example.jpg'),'YOLOv8n fine-tuned prediction on one held-out egocentric frame; predicted bowl at confidence 0.92', {left:665,top:145,width:550,height:390});
 body(s,'Training curves use 512 px validation during training. The paired pretrained/fine-tuned comparison on slide 11 uses 640 px. Prediction image is illustrative, not an accuracy measure; labels were trained from teacher pseudo-labels.',52,564,1168,78,14);
}

// 14 — Sample Outputs – Final report
{
 const s=base('Sample Outputs – Final report',14);
 textbox(s,'Example timing sequence · recorded response trace: 19.448 s',52,95,1170,28,17,{bold:true,color:C.gray});
 await addImage(s,path.join(ROOT,'presentation/evidence/website_answer_cropped.png'),'Project interface screenshot showing a scene question, answer, verification status, and timing', {left:48,top:137,width:790,height:343});
 textbox(s,'Observed application output',52,492,760,23,14,{bold:true,color:C.black});
 body(s,'Question: “What is the closest object in front of me?”  ·  Response: “There’s a very near obstacle directly in front of you. The closest object I can detect is a very near object, which I cannot currently identify by name.”\nRecorded trace: 7 detections · 3 POIs · verified · 19.448 s end-to-end.',52,521,760,90,12);
 textbox(s,'Interaction sequence',872,132,340,24,16,{bold:true,color:C.black});
 const seq=[['0–5 s','Camera frames update; depth worker refreshes state.'],['At 5 s','User asks the scene question.'],['5–10 s','Query selects frame, detections, regions and POIs.'],['10–15 s','VLM reasoning continues; UI remains in waiting state.'],['After 15 s','Response appears when checks complete; saved trace: 19.448 s.']];
 for(let i=0;i<seq.length;i++){
   const y=165+i*60;
   s.shapes.add({geometry:'rect',position:{left:866,top:y,width:346,height:52},fill:i===3?'#F8F0DA':(i===4?'#EAF2E5':'#E7F0F8'),line:{style:'solid',fill:'#8293A6',width:1}});
   textbox(s,seq[i][0],878,y+7,84,19,12,{bold:true,color:C.black});
   textbox(s,seq[i][1],962,y+5,238,42,10.5,{color:C.body});
 }
 textbox(s,'Obstacle / blocker handling',52,627,250,22,14,{bold:true,color:C.black});
 textbox(s,'Stale frame → ask for a fresh frame. Empty segmentation → use detector boxes. Unsupported VLM answer → strict retry, then conservative answer marked unverified.',300,624,908,42,12,{color:C.body});
}

// 15 — Conclusion and Future Scope
{
 const s=base('Conclusion and Future Scope',15);
 textbox(s,'Conclusion',54,116,500,32,20,{bold:true,color:C.black});
 body(s,'The completed application links camera input, detection, segmentation, relative depth, POI evidence, VLM reasoning, answer checks, and browser voice interaction.\n\nOn 91 held-out egocentric frames, YOLOv8n precision changed from 34.58% to 60.02%; recall changed from 32.72% to 30.09%. mAP@0.5 remained 33.78%; mAP@0.5:0.95 changed from 24.05% to 24.52%.\n\nThe final system demonstrates a recorded query with 7 detections, 3 POIs, verified response, and 19.448 s total logged latency. The deck also reports published depth, segmentation, and VLM benchmarks.',54,160,540,310,17);
 textbox(s,'Future scope',656,116,500,32,20,{bold:true,color:C.black});
 body(s,'Extend evaluation with human-annotated egocentric depth, masks, and spatial question-answer data.\n\nMeasure POI selection and answer grounding across matched image-only, POI, depth, and verification conditions.\n\nCompare local VLM deployment with the cloud VLM under the same questions and latency boundary.\n\nMeasure speech recognition with human speakers and report word error rate.\n\nPort the completed web system to Raspberry Pi and measure end-to-end latency, throughput, and power.',656,160,560,380,16);
}

// 16 — Publications / Paper Submission Details
{
 const s=base('Publications / Paper Submission Details',16);
 const rows=[['Research output','Details'],['Degree project','M.Tech Dissertation, Department of Information Technology, CBIT Hyderabad'],['Project title','Depth-Aware, Voice-Interactive Scene Understanding Using Egocentric Vision and a Vision-Language Model'],['Implemented application','Browser camera and file input, perception pipeline, POI evidence, VLM response checks, voice input and output'],['Evaluation reported','YOLOv8n egocentric paired evaluation and cited model-wise published benchmarks'],['Base paper','Arystanbekov, Varol and Yazici, IEEE TNSRE, 2026, DOI 10.1109/TNSRE.2026.3696447']];
 table(s,rows,78,142,1124,355,[315,809],16);
 textbox(s,'All published values are identified by their original sources in the references.',82,548,1100,38,16,{italic:true,color:C.gray});
}

// 17 — References
{
 const s=base('References',17);
 const refs='[1] B. Arystanbekov, H. A. Varol, and A. Yazici, “Edge-Based Vision-Language Assistive System for the Visually Impaired: A Quantized VLM Approach,” IEEE Transactions on Neural Systems and Rehabilitation Engineering, 2026, doi: 10.1109/TNSRE.2026.3696447.\n\n[2] K. Grauman et al., “Ego4D: Around the World in 3,000 Hours of Egocentric Video,” CVPR, 2022, doi: 10.1109/CVPR52688.2022.01842.\n\n[3] L. Yang et al., “Depth Anything V2,” Advances in Neural Information Processing Systems 37, 2024; arXiv:2406.09414.\n\n[4] X. Zhao et al., “Fast Segment Anything,” arXiv:2306.12156, 2023.\n\n[5] Ultralytics, “YOLOv8,” official documentation, docs.ultralytics.com/models/yolov8.\n\n[6] Weikai H., “ego4d-random-views-20k,” Hugging Face dataset card. Ego4D source data remain subject to Ego4D terms.';
 body(s,refs,52,105,1175,520,15);
}

// Speaker notes preserve provenance and distinctions for defense use.
p.slides.getItem(4).speakerNotes.text='Sources: Ego4D CVPR 2022; Ultralytics YOLOv8 docs; Depth Anything V2 NeurIPS 2024; FastSAM arXiv:2306.12156; Arystanbekov et al., IEEE TNSRE 2026. Published metrics are separate from project measurements.';
p.slides.getItem(5).speakerNotes.text='Published values are reported under their source papers and datasets. They are not results reproduced in this project.';
p.slides.getItem(8).speakerNotes.text='Architecture detail follows smart_glasses/main.py, perception.py, query_pipeline.py, state.py, metrics.py, and config.py. Frames and depth/POI state are held in memory; per-query metrics are appended to smart_glasses/logs/query_metrics.csv. The Gemini API receives image and POI evidence in the present pipeline.';
p.slides.getItem(9).speakerNotes.text='Terminal panels use a simulated layout. Input filename, query, answer, verification, counts, and timing were taken from samples/sample_scene.png, the saved interface screenshot, and the matching query_metrics.csv record (query ID 2f39bf45ef7f). The layout is illustrative; the recorded application output is the source for the values.';
p.slides.getItem(10).speakerNotes.text='Source project files: docs/yolo_ego_metrics.json, runs/val_pretrained, runs/val_finetuned. Validation labels were teacher pseudo-labels generated by YOLOv8x at confidence >=0.35; no human labels. Model trained at 512px; paired evaluation at 640px. One paired comparison only.';
p.slides.getItem(11).speakerNotes.text='Base-paper values: Arystanbekov et al., IEEE TNSRE (2026), DOI 10.1109/TNSRE.2026.3696447. The paper uses LLaVA-NeXT-13B quantized W4A16 on Jetson Orin NX; project uses Gemini API and has no labeled QA set. No direct comparison.';
p.slides.getItem(12).speakerNotes.text='Left image: runs/ego_yolov8n/results.png, 12-epoch training curves at 512px. Right image is a single visual inference on a video-held-out frame using models/yolov8n_ego.pt; not a metric or ground-truth validation.';
p.slides.getItem(13).speakerNotes.text='Source: report/figures/website_answer.png. Captured project interface response with a sample file frame, selected POI evidence, verification state, and recorded timing.';

// Export editable PPTX and per-slide render evidence.
const draft=path.join(OUT,'candidate.pptx');
console.log('SLIDES_BEFORE_EXPORT',p.slides.items.length);
await (await PresentationFile.exportPptx(p)).save(draft);
for(let i=0;i<p.slides.items.length;i++) {
  const blob=await p.export({slide:p.slides.getItem(i),format:'png',scale:1});
  await fs.writeFile(path.join(RENDER,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
}
console.log(JSON.stringify({slides:p.slides.items.length,draft,final:FINAL,renders:RENDER}));
