import path from 'node:path';
import fs from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
const SKILL_DIR='/Users/abhiramabhiram/.codex/plugins/cache/openai-primary-runtime/presentations/26.1130.11929/skills/presentations';
const workspaceDir='/Users/abhiramabhiram/sceneawareness';
const candidatePath=path.join(workspaceDir,'presentation/build/candidate.pptx');
const finalPath=path.join(workspaceDir,'presentation/final/Depth_Aware_Scene_Understanding_Research_Final_Submission_v2.pptx');
const stagingDir=path.join(workspaceDir,'presentation/build/finalizer');
await fs.mkdir(stagingDir,{recursive:true});
await fs.mkdir(path.dirname(finalPath),{recursive:true});
const {finalizePresentation}=await import(pathToFileURL(path.join(SKILL_DIR,'container_tools/artifact_tool_utils.mjs')).href);
const result=await finalizePresentation({
  explicitTotalSlideCount:17,
  requiredNativeTableOwnerSlides:[5,6,7,10,11,12,16],
  requiredNativeChartOwnerSlides:[11],
  materializeLiteralChartWorkbooks:true,
  chartSources:{'ppt/slides/charts/chart1.xml':'Project paired YOLOv8n metrics in docs/yolo_ego_metrics.json; chart displays precision, recall, mAP50 and mAP50-95 for pretrained and fine-tuned weights.'},
  workspaceDir,candidatePath,finalPath,
  pythonExecutable:'/Users/abhiramabhiram/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',
  integrityValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',...([5,6,7,10,11,12,16].flatMap(n=>['--require-native-table-slide',String(n)]))],
  fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,
  receiptPath:path.join(stagingDir,'validation_final_submission_v2.json')
});
console.log(JSON.stringify(result));
