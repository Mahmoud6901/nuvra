// Hands-free trigger controls in Settings and voice stop-phrase stripping in the recording pill.
const assert=require('node:assert/strict');
const vm=require('node:vm');
const {boot,flush}=require('./test_translation_ui.cjs');

(async()=>{
 // 1. Settings UI shows hands-free triggers in native desktop mode and saves voice & gesture preferences.
 let triggerPayload={
  nativeDesktop:true,
  voice:{enabled:false,startPhrase:'Hey Nuvra',stopPhrase:'Send Nuvra',micName:'',mics:[{name:'Built-in Mic',default:true},{name:'BOYA mini 2',default:false}],available:true,modelReady:false,modelMb:78.2,download:{state:'idle',done:0,total:78203619,error:null},state:'off',error:null},
  gesture:{enabled:false,startGesture:'Victory',stopGesture:'Closed_Fist',cameraIndex:0,cameras:[{index:0,name:'Built-in Camera'},{index:1,name:'External 2K Camera'}],available:true,modelReady:false,modelMb:8.4,download:{state:'idle',done:0,total:8373440,error:null},state:'off',error:null},
 };
 const app=boot({status:{nativeDesktop:true},language:'en'});
 const origFetch=app.context.fetch;
 app.context.fetch=async(url,options)=>{
  const body=options?.body?JSON.parse(options.body):undefined;
  app.requests.push({url,body});
  if(url==='/api/triggers')return {ok:true,json:async()=>triggerPayload};
  if(url==='/api/triggers/voice'){
   triggerPayload={...triggerPayload,voice:{...triggerPayload.voice,...body,state:(body.enabled??triggerPayload.voice.enabled)?(triggerPayload.voice.modelReady?'listening':'needs_model'):'off'}};
   return {ok:true,json:async()=>triggerPayload};
  }
  if(url==='/api/triggers/voice/download'){
   triggerPayload={...triggerPayload,voice:{...triggerPayload.voice,modelReady:true,download:{state:'done',done:78203619,total:78203619,error:null},state:triggerPayload.voice.enabled?'listening':'off'}};
   return {ok:true,json:async()=>triggerPayload.voice.download};
  }
  if(url==='/api/triggers/gesture'){
   triggerPayload={...triggerPayload,gesture:{...triggerPayload.gesture,...body,state:(body.enabled??triggerPayload.gesture.enabled)?(triggerPayload.gesture.modelReady?'watching':'needs_model'):'off'}};
   return {ok:true,json:async()=>triggerPayload};
  }
  if(url==='/api/triggers/gesture/download'){
   triggerPayload={...triggerPayload,gesture:{...triggerPayload.gesture,modelReady:true,download:{state:'done',done:8373440,total:8373440,error:null},state:triggerPayload.gesture.enabled?'watching':'off'}};
   return {ok:true,json:async()=>triggerPayload.gesture.download};
  }
  return origFetch(url,options);
 };
 await flush();
 const n=app.nodes;
 await n.get('settingsButton').click();
 await flush();

 assert.equal(n.get('triggerSettings').hidden,false);
 assert.equal(n.get('voiceStartPhrase').value,'Hey Nuvra');
 assert.equal(n.get('voiceStopPhrase').value,'Send Nuvra');
 assert.equal(n.get('voiceTriggerStatus').textContent,'Off');
 assert.equal(n.get('voiceModelRow').hidden,false);
 assert.equal(n.get('gestureModelRow').hidden,false);

 // Download voice model, select microphone, enable voice trigger, and update phrases.
 await n.get('voiceModelDownload').click();
 await flush();
 assert.deepEqual(app.posted('/api/triggers/voice/download').at(-1).body,{model:'whisper_tiny'});
 assert.equal(n.get('voiceModelRow').hidden,true);

 assert.ok(n.get('voiceMicSelect').innerHTML.includes('BOYA mini 2'));
 n.get('voiceMicSelect').value='BOYA mini 2';
 await n.get('voiceMicSelect').listeners.change();
 await flush();
 assert.deepEqual(app.posted('/api/triggers/voice').at(-1).body,{micName:'BOYA mini 2'});
 assert.equal(n.get('voiceMicSelect').value,'BOYA mini 2');

 n.get('voiceTriggerEnabled').checked=true;
 await n.get('voiceTriggerEnabled').listeners.change();
 await flush();
 assert.equal(app.posted('/api/triggers/voice').at(-1).body.enabled,true);
 assert.equal(n.get('voiceTriggerStatus').textContent,'On · listening for your voice phrase');

 n.get('voiceStartPhrase').value='Open Nuvra';
 n.get('voiceStopPhrase').value='Finish Nuvra';
 await n.get('voiceTriggerSave').click();
 await flush();
 assert.deepEqual(app.posted('/api/triggers/voice').at(-1).body,{startPhrase:'Open Nuvra',stopPhrase:'Finish Nuvra'});

 // Download gesture model, then enable gesture trigger and verify duplicate start/stop guard.
 await n.get('gestureModelDownload').click();
 await flush();
 assert.deepEqual(app.posted('/api/triggers/gesture/download').at(-1).body,{model:'gesture_recognizer'});
 assert.equal(n.get('gestureModelRow').hidden,true);

 n.get('gestureTriggerEnabled').checked=true;
 await n.get('gestureTriggerEnabled').listeners.change();
 await flush();
 assert.equal(n.get('gestureTriggerStatus').textContent,'On · watching the camera for hand gestures');

 // Switch to external camera (index 1) and verify it posts cameraIndex: 1.
 assert.ok(n.get('gestureCameraSelect').innerHTML.includes('External 2K Camera'));
 n.get('gestureCameraSelect').value='1';
 await n.get('gestureCameraSelect').listeners.change();
 await flush();
 assert.deepEqual(app.posted('/api/triggers/gesture').at(-1).body,{cameraIndex:1});
 assert.equal(n.get('gestureCameraSelect').value,'1');

 n.get('gestureStopSelect').value='Victory';
 await n.get('gestureStopSelect').listeners.change();
 await flush();
 assert.equal(n.get('notice').textContent,'The stop gesture must be different from the start gesture.');

 // 2. Voice stop phrase stripping helper handles English and Arabic cleanly.
 const strip=(text,phrase)=>vm.runInContext(`stripTrailingStopPhrase(${JSON.stringify(text)},${JSON.stringify(phrase)})`,app.context);
 assert.equal(strip('Fix the login bug. Send Nuvra!','Send Nuvra'),'Fix the login bug');
 assert.equal(strip('صلّح المشكلة خلاص نوفرا','خلاص نوفرا'),'صلّح المشكلة');
 assert.equal(strip('Send Nuvra is in the middle','Send Nuvra'),'Send Nuvra is in the middle');

 console.log('Hands-free triggers UI: voice phrases, gesture choices, model download, and stop-phrase stripping verified.');
})().catch(e=>{console.error(e);process.exitCode=1;});
