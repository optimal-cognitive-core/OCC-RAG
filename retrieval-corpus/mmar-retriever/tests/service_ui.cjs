// Run the actual page script across fresh DOM instances sharing browser storage.
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const html = fs.readFileSync(process.argv[2], 'utf8');
class Node {
  constructor() {
    Object.assign(this, {children:[], value:'', textContent:'', className:'', listeners:{}, hidden:false, open:false, scrollHeight:1000, scrollTop:0, clientHeight:200});
    this.classList = {remove:name => { this.className = this.className.split(' ').filter(x => x !== name).join(' '); }};
  }
  get options() { return this.children; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  add(node) { this.append(node); }
  addEventListener(name, fn) { this.listeners[name] = fn; }
  focus() {}
}
const storage = map => ({getItem:key => map.get(key) ?? null, setItem:(key,value) => map.set(key,String(value)), removeItem:key => map.delete(key)});
const session = new Map(), local = new Map();
const metrics = {answer_tokens:20,tokens_per_second:2.5};
const server = {job:null, posts:0, failures:0, losePost:false, busyOnPost:false};
const corpora = [{id:'archive',name:'Archive',searchable:true,status:'ready',files:['archive.txt'],error:''}, {id:'other',name:'Other',searchable:true,status:'ready',files:['other.txt'],error:''}];
function newJob() {
  return {id:`job-${server.posts}`,phase:'generating',corpus_id:'archive',question:'When did the archive open?',top_k:2,started_at:Date.now()/1000,reasoning:'Checking <script>literal text</script>\nThe date is 1994.',metrics};
}
function complete() {
  server.job.phase = 'ready';
  server.job.result = {status:'ANSWERABLE',answer:'1994',full_answer:'The archive opened in 1994.',documents:['archive.txt'],model_used:true,reasoning:server.job.reasoning,metrics:{...metrics,answer_tokens:32}};
}
function page() {
  const nodes = new Map();
  for (const match of html.matchAll(/<[^>]+\bid="([^"]+)"[^>]*>/g)) {
    const node = new Node();
    node.value = match[0].match(/\bvalue="([^"]*)"/)?.[1] || '';
    node.hidden = /\bhidden\b/.test(match[0]);
    nodes.set(match[1], node);
  }
  let closed = false;
  const document = {getElementById:id => { assert(nodes.has(id), `Missing element ${id}`); return nodes.get(id); }, createElement:tag => Object.assign(new Node(), {tagName:tag})};
  const context = vm.createContext({document,Date,encodeURIComponent,localStorage:storage(local),sessionStorage:storage(session),
    Option:function(text,value) { this.textContent=text; this.value=value; },
    setTimeout:fn => setTimeout(() => { if (!closed) fn(); }, 1), setInterval:() => 1,
    fetch:async (path, options) => {
      const response = (data, status=200) => ({ok:status===200,status,json:async()=>JSON.parse(JSON.stringify(data))});
      if (closed) return new Promise(()=>{});
      if (path === '/api/corpora') return response({corpora});
      if (path === '/api/answer/active') return response({job:['processing_context','reasoning','generating','cancelling'].includes(server.job?.phase) ? server.job : null});
      if (path === '/api/answer' && options.method === 'POST') {
        server.posts++;
        if (server.busyOnPost) { server.busyOnPost=false; return response({error:'Already generating',job_id:server.job.id},409); }
        const input=JSON.parse(options.body);
        server.job={...newJob(), corpus_id:input.id, question:input.question, top_k:input.top_k};
        if (server.losePost) { server.losePost=false; throw new Error('Lost POST response'); }
        return response({id:server.job.id});
      }
      if (path.startsWith('/api/answer?id=')) {
        if (server.failures) { server.failures--; throw new Error('Temporary disconnection'); }
        return server.job && path.endsWith(server.job.id) ? response(server.job) : response({error:'Answer request expired or the service restarted. Please ask again.'},404);
      }
      if (path === '/api/answer/cancel') {
        assert.strictEqual(JSON.parse(options.body).id, server.job.id);
        server.job.phase='cancelling';
        return response(server.job);
      }
      throw new Error(`Unexpected API ${path}`);
    }
  });
  const script=html.split('<script>')[1].split('</script>')[0].replace('\ninitialize();','\nglobalThis.initializing = initialize();');
  vm.runInContext(script,context);
  return {nodes,context,close:()=>{closed=true;},run:code=>vm.runInContext(code,context)};
}
const tick = () => new Promise(resolve=>setTimeout(resolve,2));
async function until(predicate) {
  for(let i=0;i<500;i++) { if(predicate()) return; await tick(); }
  throw new Error('UI did not reach expected state');
}
const event = id => ({preventDefault(){},submitter:{id}});
const text = node => [node.textContent,...node.children.map(text)].join(' ');
(async()=>{
  assert(!html.includes('Local document library'));
  assert(!html.includes('Ask a question, get a grounded answer'));
  assert(!html.includes('Answers based on'));
  let p=page(); await p.context.initializing;
  assert.strictEqual(p.nodes.get('connection-error').textContent, '');
  assert(p.nodes.has('corpus') && !p.nodes.has('corpus-info') && !p.nodes.has('progress'));
  assert(!p.nodes.has('open-form') && !p.nodes.has('index-path'));
  assert.strictEqual(p.nodes.get('corpus').options.length, 2);
  assert.strictEqual(p.nodes.get('search-button').disabled,false);
  p.run("showJob({id:'prefill',phase:'processing_context',question:'Question?',started_at:Date.now()/1000})");
  assert(p.nodes.get('result-state').textContent.includes('Processing context'));
  assert(!p.nodes.get('result-state').textContent.includes('Generating answer'));
  p.run("showJob({phase:'reasoning',reasoning:'Checking dates',started_at:Date.now()/1000})");
  assert(p.nodes.get('result-state').textContent.includes('Reasoning…'));
  assert(p.nodes.get('reasoning-summary').textContent.includes('generating'));
  p.run("showJob({phase:'generating',reasoning:'Checking dates',started_at:Date.now()/1000})");
  assert(p.nodes.get('result-state').textContent.includes('Generating answer…'));
  assert.strictEqual(p.nodes.get('reasoning-summary').textContent, 'Model reasoning');
  p.nodes.get('question').value='When did the archive open?'; p.nodes.get('top-k').value='2';
  p.nodes.get('question').listeners.input(); p.nodes.get('top-k').listeners.input();
  p.nodes.get('search-form').listeners.submit(event('search-button'));
  await until(()=>p.nodes.get('reasoning-text').textContent.includes('1994'));
  assert.strictEqual(p.nodes.get('corpus').disabled,true);
  assert.strictEqual(p.nodes.get('result-state').hidden,false);
  assert(!p.nodes.get('result-state').textContent.includes('tokens generated'));
  assert(text(p.nodes.get('live-metrics')).includes('Answer tokens: 20'));
  assert.strictEqual(p.nodes.get('stop-button').hidden,false);
  assert.strictEqual(p.nodes.get('reasoning-text').children.length,0);
  assert.strictEqual(session.get('answer-job-id'),server.job.id);
  p.close();
  // A page reload discovers the running job and restores fields and live output.
  p=page(); await until(()=>p.nodes.get('reasoning-text').textContent.includes('1994'));
  assert.strictEqual(p.nodes.get('question').value,server.job.question);
  assert.strictEqual(p.nodes.get('top-k').value,'2');
  assert.strictEqual(p.nodes.has('retrieved-chunks'),false);
  assert.strictEqual(p.nodes.has('chunk-inspector'),false);
  assert.strictEqual(server.posts,1);
  // A failed poll must reconnect to the same job, not enable another generation.
  server.failures=10000;
  await until(()=>p.nodes.get('result-state').textContent.includes('Reconnecting'));
  assert.strictEqual(p.nodes.get('search-button').disabled,true);
  server.failures=0;
  await until(()=>p.nodes.get('result-state').textContent.includes('Generating answer'));
  complete(); await p.context.initializing;
  assert(text(p.nodes.get('results')).includes('1994'));
  const full = p.nodes.get('results').children[0].children.find(node => node.className === 'full-answer');
  assert(full && full.tagName === 'details' && !full.open);
  assert.strictEqual(full.children[0].tagName, 'summary');
  assert.strictEqual(full.children[0].textContent, 'Full answer');
  assert(text(full).includes('The archive opened in 1994.'));
  for (const value of [undefined, '', '   ']) {
    p.context.shortResult = {...server.job.result, full_answer:value};
    p.run("showAnswer(shortResult, 'Question')");
    assert(!p.nodes.get('results').children[0].children.some(node => node.className === 'full-answer'));
  }
  p.context.unanswerableResult = {...server.job.result, status:'UNANSWERABLE', answer:'Model-specific refusal', full_answer:'Extra explanation that should be hidden'};
  p.run('showAnswer(unanswerableResult)');
  const unavailableCard = p.nodes.get('results').children[0];
  assert.strictEqual(unavailableCard.children.find(node => node.className === 'short-answer passage').textContent, 'Not enough information');
  assert(!unavailableCard.children.some(node => node.className === 'full-answer'));
  assert(!text(unavailableCard).includes('Model-specific refusal'));
  assert.strictEqual(p.nodes.get('search-button').disabled,false);
  // A completed result and a newly typed draft both survive reloading.
  p.nodes.get('question').value='A new draft'; p.nodes.get('question').listeners.input(); p.close();
  p=page(); await p.context.initializing;
  assert.strictEqual(p.nodes.get('question').value,'A new draft');
  assert(text(p.nodes.get('results')).includes('1994'));
  // Missing local job ID (e.g. another tab) still recovers the server's active job.
  p.close(); session.delete('answer-job-id'); server.job=newJob();
  p=page(); await until(()=>p.nodes.get('reasoning-text').textContent.includes('1994'));
  complete(); await p.context.initializing;
  // Another tab can start a job after discovery; a 409 reconnects to its ID.
  server.job=newJob(); server.busyOnPost=true;
  const busy=p.nodes.get('search-form').listeners.submit(event('search-button'));
  await until(()=>p.nodes.get('result-state').textContent.includes('Generating answer'));
  assert.strictEqual(p.nodes.get('question').value,server.job.question);
  complete(); await busy;
  // A lost POST response must not launch a second generation.
  server.losePost=true;
  const posts=server.posts;
  const lost=p.nodes.get('search-form').listeners.submit(event('search-button'));
  await until(()=>server.posts>posts && p.nodes.get('result-state').textContent.includes('Generating answer'));
  complete(); await lost;
  assert.strictEqual(server.posts,posts+1);
  // Stop holds the form until the worker confirms cancellation, including reload.
  const stoppingJob=p.nodes.get('search-form').listeners.submit(event('search-button'));
  await until(()=>p.nodes.get('result-state').textContent.includes('Generating answer'));
  await p.nodes.get('stop-button').listeners.click();
  assert.strictEqual(p.nodes.get('search-button').disabled,true);
  assert.strictEqual(p.nodes.get('stop-button').disabled,true);
  p.close(); p=page();
  await until(()=>p.nodes.get('result-state').textContent.includes('Stopping generation'));
  assert.strictEqual(p.nodes.get('stop-button').disabled,true);
  server.job.phase='cancelled';
  await p.context.initializing;
  assert.strictEqual(p.nodes.get('question').disabled,false);
  assert.strictEqual(p.nodes.get('search-button').disabled,false);
  assert.strictEqual(p.nodes.get('stop-button').hidden,true);
  assert(p.nodes.get('result-state').textContent.includes('Generation stopped'));
  assert(text(p.nodes.get('live-metrics')).includes('Answer tokens: 20'));
  p.nodes.get('question').value='A replacement question';
  const replacement=p.nodes.get('search-form').listeners.submit(event('search-button'));
  await until(()=>p.nodes.get('result-state').textContent.includes('Generating answer'));
  assert.strictEqual(server.job.question,'A replacement question');
  complete(); await replacement;
  assert(text(p.nodes.get('results')).includes('Answer tokens: 32'));
  // Server restart expires the remembered ID and allows a new request.
  p.close(); server.job=null;
  p=page(); await p.context.initializing;
  assert.strictEqual(session.has('answer-job-id'),false);
  assert(p.nodes.get('result-state').textContent.includes('expired'));
  assert.strictEqual(p.nodes.get('search-button').disabled,false);
  assert(!p.nodes.has('create-button') && !p.nodes.has('rebuild-button'));
  corpora.push({id:'opened',name:'mixed',searchable:true,status:'ready',files:['badminton.txt'],error:''});
  await p.run('refresh()');
  p.nodes.get('corpus').value = 'opened';
  p.nodes.get('corpus').listeners.change();
  assert.strictEqual(p.run('selected'), 'opened');
  assert.strictEqual(p.nodes.get('search-hint').hidden, true);
  assert.strictEqual(p.nodes.get('search-button').disabled, false);
  assert.strictEqual(p.nodes.get('suggested-question').options.length, 7);
  p.nodes.get('question').value = 'archive';
  const openedAnswer = p.nodes.get('search-form').listeners.submit(event('search-button'));
  await until(() => p.nodes.get('result-state').textContent.includes('Generating answer'));
  assert.strictEqual(p.nodes.get('corpus').disabled, true);
  complete(); await openedAnswer;
  assert.strictEqual(p.nodes.get('corpus').disabled, false);
  // Presets follow the corpus name, even when its documents are renamed.
  const presets = [
    ['literature', ['Romeo_and_Juliet.txt', 'Hamlet.docx'], [
      'Where was the author of the play about the Capulet and Montague families born?',
      'What is the title of the tragedy by the author of Hamlet that is set in Verona?',
      'Name one other work by the author of Romeo and Juliet.',
      'Lady Montague, King Lear, and Ophelia are all Shakespearean characters. What are the titles of the corresponding works?',
    ]],
    ['sports', ['long_distance_running.txt', 'athletics.pdf', 'marathon.docx'], [
      'Which is longer, the longest standard track running event or the international cross-country race for junior men?',
      'Why can a cross-country team win even if none of its runners finishes first?',
    ]],
    ['medicine', ['gastritis.txt', 'stomach.docx', 'human_digestive_system.pdf'], [
      'Which vitamin can become deficient because of autoimmune gastritis, and where is it normally absorbed?',
      'What is the name of an inflammation of the lining of the organ that the Ancient Greeks named gaster?',
    ]],
  ];
  for (const [name, files, questions] of presets) {
    corpora.push({id:name,name,files,searchable:true,status:'ready',error:''});
    await p.run('refresh()');
    p.nodes.get('corpus').value = name;
    p.nodes.get('corpus').listeners.change();
    assert.deepStrictEqual(Array.from(p.nodes.get('suggested-question').options).slice(1).map(option => option.value), questions);
    corpora.find(corpus => corpus.id === name).files = ['renamed-document.pdf'];
    await p.run('refresh()');
    assert.deepStrictEqual(Array.from(p.nodes.get('suggested-question').options).slice(1).map(option => option.value), questions);
  }
  // A custom corpus does not inherit presets from matching filenames.
  corpora.push({id:'custom',name:'custom',files:['gastritis.txt','badminton.txt'],searchable:true,status:'ready',error:''});
  await p.run('refresh()');
  p.nodes.get('corpus').value = 'custom';
  p.nodes.get('corpus').listeners.change();
  assert.strictEqual(p.nodes.get('suggested-question').options.length, 1);
  assert.strictEqual(p.nodes.get('suggested-question').disabled, true);
  assert.strictEqual(p.nodes.get('question').disabled, false);
  // Removing all indexes disables search and displays an empty-state option.
  corpora.length = 0;
  await p.run('refresh()');
  assert.strictEqual(p.nodes.get('corpus').options[0].textContent, 'No indexes available');
  assert.strictEqual(p.nodes.get('search-button').disabled, true);
  p.close();
  console.log('PASS: reload while generating, drafts, completed answers, reconnect, active discovery, busy race, lost POST, server restart, stop and ask again, total tokens');
})().catch(err=>{console.error(err);process.exit(1);});
