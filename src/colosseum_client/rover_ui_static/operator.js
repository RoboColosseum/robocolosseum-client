// The operator page: the terminal flow's prompts as forms, the live camera and telemetry,
// a map of the rover and the mission's checkpoints, and the Earth Rovers SDK dashboard's
// drive controls (d-pad / WASD streamed at 10 Hz while held, exactly one zero on release).
(function () {
  const $ = id => document.getElementById(id);
  // Each track has its own page (/open, /fine-tuning); the page's track is fixed by the server in <body data-track>.
  const PAGE_TRACK = document.body.dataset.track || '';
  const TRACK_NAMES = { open: 'Open track', 'fine-tuning': 'Fine-tune track' };
  const escHtml = text => String(text == null ? '' : text).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const botSlug = text => String(text || '').trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
  const sameTrack = track => !PAGE_TRACK || !track || String(track).replace('_', '-') === PAGE_TRACK;
  let missions = [], lastPrompt = 0, state = {};
  const aiDriving = s => !!(s && s.harness && s.harness.active);  // an AI drive holds the rover (its ride and the model)
  async function api(path, body) {
    const r = await fetch(path, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
    return r.json();
  }

  /* ---------- Map (after the SDK's dashboard-map.js) ---------- */
  const RoverMap = (function () {
    const MAX_TRAIL = 500, CHECKPOINT_RADIUS_M = 15, ZOOM = 18;
    const ROVER_SVG = '<svg width="34" height="34" viewBox="0 0 34 34" xmlns="http://www.w3.org/2000/svg">' +
      '<circle cx="17" cy="17" r="9" fill="#171e26" stroke="#ffb224" stroke-width="2"/>' +
      '<path d="M17 3 L22 13 L17 10.5 L12 13 Z" fill="#ffb224"/></svg>';
    let map = null, rover = null, arrow = null, trail = null, follow = true, suppress = false;
    let checkpointLayer = null, goalMarker = null, checkpoints = [], destination = null, goal = null;

    function init() {
      map = L.map('map', { zoomControl: true }).setView([0, 0], 2);
      L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: '&copy; OpenStreetMap contributors' }).addTo(map);
      trail = L.polyline([], { color: '#ffb224', weight: 3, opacity: 0.7 }).addTo(map);
      checkpointLayer = L.layerGroup().addTo(map);
      map.on('dragstart', () => { if (!suppress) { follow = false; $('follow').checked = false; } });  // a drag turns follow off
      setTimeout(() => map.invalidateSize(), 200);
    }
    function pan(latlng, zoom) { suppress = true; if (zoom) map.setView(latlng, zoom); else map.panTo(latlng); suppress = false; }
    // Coinciding checkpoints share one marker as a segmented pill; the destination pulses.
    function icon(items) {
      const segs = items.map(cp => `<span class="cp-seg${cp.sequence === destination ? ' next' : ''}">${cp.sequence}</span>`).join('');
      const hasNext = items.some(cp => cp.sequence === destination);
      const title = items.map(cp => 'Checkpoint ' + cp.sequence + (cp.sequence === destination ? ' (destination)' : '')).join('\n');
      const width = Math.max(26, items.length * 26);
      return L.divIcon({ className: '', html: `<div class="cp-marker${hasNext ? ' has-next' : ''}" title="${title}">${segs}</div>`, iconSize: [width, 24], iconAnchor: [width / 2, 12] });
    }
    function setCheckpoints(list, dest) {
      checkpoints = (list || []).map(cp => ({ sequence: Number(cp.sequence), lat: parseFloat(cp.latitude), lng: parseFloat(cp.longitude) }))
        .filter(cp => isFinite(cp.lat) && isFinite(cp.lng));
      destination = dest == null || dest === '' ? (checkpoints.length ? checkpoints[checkpoints.length - 1].sequence : null) : Number(dest);
      checkpointLayer.clearLayers();
      const grouped = {};
      checkpoints.forEach(cp => { const key = cp.lat + ',' + cp.lng; (grouped[key] = grouped[key] || []).push(cp); });
      Object.values(grouped).forEach(items => {
        items.sort((a, b) => a.sequence - b.sequence);
        const latlng = [items[0].lat, items[0].lng];
        L.circle(latlng, { radius: CHECKPOINT_RADIUS_M, color: '#6cb2e6', weight: 1.5, opacity: 0.7, fillColor: '#6cb2e6', fillOpacity: 0.12, interactive: false }).addTo(checkpointLayer);
        L.marker(latlng, { icon: icon(items) }).addTo(checkpointLayer);
      });
      if (checkpoints.length) {
        const bounds = checkpoints.map(cp => [cp.lat, cp.lng]);
        if (rover) bounds.push([rover.getLatLng().lat, rover.getLatLng().lng]);
        suppress = true; map.fitBounds(bounds, { maxZoom: ZOOM, padding: [30, 30] }); suppress = false;
      }
    }
    function setGoal(next) {
      const same = (!next && !goal) || (next && goal && next.latitude === goal.latitude && next.longitude === goal.longitude);
      if (same) return;
      goal = next || null;
      if (goalMarker) { map.removeLayer(goalMarker); goalMarker = null; }
      if (goal) goalMarker = L.marker([goal.latitude, goal.longitude], { icon: L.divIcon({ className: '', html: '<div class="goal-marker" title="Trial goal"></div>', iconSize: [22, 22], iconAnchor: [11, 11] }), zIndexOffset: 900 }).addTo(map);
    }
    function updateRover(lat, lng, heading) {
      const latlng = [lat, lng];
      if (!rover) {
        rover = L.marker(latlng, { icon: L.divIcon({ className: 'rover-icon', html: ROVER_SVG, iconSize: [34, 34], iconAnchor: [17, 17] }), zIndexOffset: 1000 }).addTo(map);
        pan(latlng, checkpoints.length ? null : ZOOM);
        if (checkpoints.length) setCheckpoints(checkpoints.map(cp => ({ sequence: cp.sequence, latitude: cp.lat, longitude: cp.lng })), destination);
      } else rover.setLatLng(latlng);
      if (!arrow && rover.getElement()) arrow = rover.getElement().querySelector('svg');
      if (arrow && isFinite(heading)) arrow.style.transform = `rotate(${heading}deg)`;
      const points = trail.getLatLngs(), last = points.length ? points[points.length - 1] : null;
      const moved = !last || Math.abs(last.lat - lat) > 1e-7 || Math.abs(last.lng - lng) > 1e-7;
      if (moved) {
        points.push(L.latLng(lat, lng));
        if (points.length > MAX_TRAIL) points.shift();
        trail.setLatLngs(points);
        if (follow) pan(latlng);
      }
    }
    // Where the rover should end up: the destination checkpoint, else the trial's GPS goal.
    function target() {
      const cp = checkpoints.find(c => c.sequence === destination);
      if (cp) return { lat: cp.lat, lng: cp.lng, label: 'checkpoint #' + cp.sequence };
      if (goal) return { lat: goal.latitude, lng: goal.longitude, label: 'the trial goal' };
      return null;
    }
    function setFollow(value) { follow = !!value; if (follow && rover) pan(rover.getLatLng()); }
    function clearTrail() { trail.setLatLngs([]); }
    // An Open track comparison: each side's trial path in its colour, and where Trial A started.
    const SIDE_COLOURS = { A: '#4565d8', B: '#c2457f' };
    let paths = {}, startMarker = null;
    function setComparison(sides) {
      Object.keys(SIDE_COLOURS).forEach(side => {
        const points = (sides && sides[side] && sides[side].path) || [];
        if (!paths[side]) paths[side] = L.polyline([], { color: SIDE_COLOURS[side], weight: 4, opacity: 0.85 }).addTo(map);
        paths[side].setLatLngs(points);
      });
      const start = sides && sides.A && sides.A.start;
      if (start && !startMarker) {
        startMarker = L.marker(start, { icon: L.divIcon({ className: '', html: '<div class="start-marker" title="Where Trial A started"></div>', iconSize: [22, 22], iconAnchor: [11, 11] }), zIndexOffset: 800 }).addTo(map);
      } else if (start) startMarker.setLatLng(start);
      else if (startMarker) { map.removeLayer(startMarker); startMarker = null; }
    }
    function destinationInfo() {  // the destination checkpoint and whether it is the mission's start (an out-and-back return)
      const cp = checkpoints.find(c => c.sequence === destination);
      if (!cp) return null;
      const first = checkpoints[0];
      return { sequence: cp.sequence, lat: cp.lat, lng: cp.lng, isStart: !!first && first.sequence !== cp.sequence && first.lat === cp.lat && first.lng === cp.lng, all: checkpoints };
    }
    function roverLatLng() { return rover ? rover.getLatLng() : null; }
    return { init, setCheckpoints, setGoal, updateRover, target, setFollow, clearTrail, setComparison, destinationInfo, roverLatLng };
  })();

  function distanceM(aLat, aLng, bLat, bLng) {  // haversine
    const rad = x => x * Math.PI / 180, dLat = rad(bLat - aLat), dLng = rad(bLng - aLng);
    const h = Math.sin(dLat / 2) ** 2 + Math.cos(rad(aLat)) * Math.cos(rad(bLat)) * Math.sin(dLng / 2) ** 2;
    return 6371000 * 2 * Math.atan2(Math.sqrt(h), Math.sqrt(1 - h));
  }

  /* ---------- Drive (after the SDK's dashboard.js) ---------- */
  const held = { forward: false, back: false, left: false, right: false };
  const pads = Array.from(document.querySelectorAll('.pad[data-dir]'));
  let driveTimer = null, inFlight = false, pendingCommand = null, lamp = 0, feedbackTimer = null;
  function speedScale() { return parseInt($('speed').value, 10) / 100; }
  $('speed').addEventListener('input', function () { $('speedValue').textContent = this.value + '%'; });
  function feedback(text, isError, sticky) {
    const el = $('driveStatus');
    el.textContent = text; el.className = isError ? 'err' : 'muted';
    clearTimeout(feedbackTimer);
    if (text && !sticky) feedbackTimer = setTimeout(() => { el.textContent = ''; }, 4000);
  }
  // Latest wins, but delivery stays ordered: a zero waits behind an in-flight motion command.
  function sendCommand(command) { pendingCommand = command; flush(); }
  function flush() {
    if (inFlight || !pendingCommand) return;
    const command = pendingCommand; pendingCommand = null; inFlight = true;
    fetch('/api/drive', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(command), keepalive: true })
      .then(r => r.json()).then(data => { if (data.error) { feedback(data.error, true); clearDriveState(); } })
      .catch(err => feedback(String(err.message || err), true))
      .finally(() => { inFlight = false; flush(); });
  }
  function currentCommand() {
    const scale = speedScale();  // +angular turns left, as in the FrodoBots command
    return { linear: ((held.forward ? 1 : 0) - (held.back ? 1 : 0)) * scale, angular: ((held.left ? 1 : 0) - (held.right ? 1 : 0)) * scale };
  }
  function anyHeld() { return held.forward || held.back || held.left || held.right; }
  function refreshPads() { pads.forEach(pad => pad.classList.toggle('active', held[pad.dataset.dir])); }
  function startDriving() {
    if (driveTimer) return;
    sendCommand(currentCommand());
    driveTimer = setInterval(() => { if (anyHeld()) sendCommand(currentCommand()); }, 100);  // 10 Hz while held
  }
  function stopDriving() {
    if (driveTimer) { clearInterval(driveTimer); driveTimer = null; }
    sendCommand({ linear: 0, angular: 0 });  // exactly one zero so the rover stops promptly
  }
  function clearDriveState() {  // halt the loop without transmitting (STOP and 409s have their own stop)
    if (driveTimer) { clearInterval(driveTimer); driveTimer = null; }
    held.forward = held.back = held.left = held.right = false;
    pendingCommand = null;
    refreshPads();
  }
  function setHeld(dir, value) {
    if (held[dir] === value || (value && !state.manual)) return;
    held[dir] = value;
    refreshPads();
    if (anyHeld()) startDriving(); else stopDriving();
  }
  function releaseAll() {  // page-safety events: the rover must not keep a held command
    if (!anyHeld() && !driveTimer) return;
    held.forward = held.back = held.left = held.right = false;
    refreshPads();
    stopDriving();
  }
  async function halt() {  // confirmed stop; while a trial drives the rover it is the trial abort
    clearDriveState();
    feedback('Stopping…', false, true);
    const data = await api('/api/halt', {});
    if (data.error) feedback(data.error, true);
    else if (data.aborting) feedback(data.ai ? 'Stopping the AI drive; it stops the rover and ends the ride.' : 'Aborting the trial; its adapter stops the rover.');
    else feedback(data.ok ? 'Stop confirmed by the rover.' : 'Stop NOT confirmed: check the rover.', !data.ok, !data.ok);
  }
  pads.forEach(pad => {
    const dir = pad.dataset.dir;
    pad.addEventListener('pointerdown', e => { e.preventDefault(); pad.setPointerCapture(e.pointerId); setHeld(dir, true); });
    ['pointerup', 'pointercancel'].forEach(evt => pad.addEventListener(evt, () => setHeld(dir, false)));
  });
  $('halt').addEventListener('click', halt);
  const KEYMAP = { KeyW: 'forward', ArrowUp: 'forward', KeyS: 'back', ArrowDown: 'back', KeyA: 'left', ArrowLeft: 'left', KeyD: 'right', ArrowRight: 'right' };
  const typing = e => ['input', 'textarea', 'select'].includes((e.target.tagName || '').toLowerCase());
  document.addEventListener('keydown', e => {
    if (e.repeat || typing(e)) return;
    const dir = KEYMAP[e.code];
    if (dir) { e.preventDefault(); setHeld(dir, true); }
    if (e.code === 'Space' && !$('halt').disabled) { e.preventDefault(); halt(); }
  });
  document.addEventListener('keyup', e => { const dir = KEYMAP[e.code]; if (dir) setHeld(dir, false); });
  window.addEventListener('blur', releaseAll);
  document.addEventListener('visibilitychange', () => { if (document.hidden) releaseAll(); });
  function renderLamp() { $('lamp').textContent = lamp ? 'Lamp off' : 'Lamp on'; $('lamp').classList.toggle('on', !!lamp); }
  $('lamp').onclick = async () => {
    const data = await api('/api/lamp', { on: !lamp });
    if (data.error) feedback(data.error, true); else { lamp = data.lamp; renderLamp(); }
  };

  /* ---------- Live video (the SDK dashboard's spectator join) ---------- */
  // The backend issues a second RTC identity with every ride (SPECTATOR_USERID / SPECTATOR_RTC_TOKEN).
  // The link's headless page keeps USERID for commands, telemetry and the policy's frames; this page
  // joins as the spectator and plays the rover's tracks directly, at the rover's frame rate.
  const RoverVideo = (function () {
    const FRONT_UID = 1000, REAR_UID = 1001;
    let client = null, current = null, switching = false, audioTrack = null, audioPlaying = false, snapshotTimer = null;
    let connState = '', lastError = '', lastReason = '';
    // Agora drops this viewer when another page joins with the same spectator identity (UID_BANNED: this page open in
    // two tabs). Then the page holds off until it is looked at again; other drops rejoin by themselves, a few times.
    let hold = false, retries = 0, retryTimer = null;
    const MAX_RETRIES = 5;
    const subscribed = {};  // 'uid:mediaType' of the tracks this page plays, for the diagnostics card
    const audioTracks = {};
    function status(text, isError) { $('videoState').textContent = text; $('videoState').className = isError ? 'err' : 'muted'; if (isError) lastError = text; }
    function placeholder(text, action) {
      $('front-placeholder').hidden = !text; $('front-placeholder').textContent = text || '';
      $('front-placeholder').classList.toggle('action', !!action);
    }
    function offerRetry(on) { $('videoRetry').hidden = !on; }
    function rejoin() {  // the next poll joins again with the current credentials
      if (retryTimer) { clearTimeout(retryTimer); retryTimer = null; }
      hold = false; current = null; offerRetry(false);
      placeholder('Reconnecting the video…');
    }
    function lost(reason) {
      if (reason === 'UID_BANNED') {  // the same viewer joined from another tab or window of this page
        hold = true; offerRetry(true);
        status('video open in another tab', true);
        placeholder('This rover video is open in another tab or window of this page. Click here, or press Reconnect video, to watch it here.', true);
        return;
      }
      if (retries >= MAX_RETRIES) {
        hold = true; offerRetry(true);
        status(`video lost (${reason || 'unknown'})`, true);
        placeholder('The video connection keeps dropping. Click here, or press Reconnect video, to try again.', true);
        return;
      }
      retries += 1; hold = true;
      status(`video dropped (${reason || 'unknown'}); reconnecting…`, true);
      retryTimer = setTimeout(rejoin, 1000 * Math.min(2 ** retries, 10));
    }
    function selectAudio() {  // prefer the front publisher; never play until the operator unmutes
      const next = audioTracks[FRONT_UID] || audioTracks[REAR_UID] || null;
      if (next !== audioTrack) {
        if (audioTrack && audioPlaying) audioTrack.stop();
        audioTrack = next;
        if (audioTrack && audioPlaying) audioTrack.play();
        if (!audioTrack) audioPlaying = false;
      }
      $('audio').disabled = !audioTrack;
      $('audio').textContent = audioPlaying ? 'Mute audio' : 'Unmute audio';
    }
    async function leave() {
      const old = client;
      client = null; current = null;
      Object.keys(audioTracks).forEach(uid => delete audioTracks[uid]);
      Object.keys(subscribed).forEach(key => delete subscribed[key]);
      connState = ''; lastError = '';
      selectAudio();
      $('rear-player').hidden = true;
      if (old) { try { await old.leave(); } catch (err) { /* already gone */ } }
    }
    function join(video) {
      current = video;
      const me = client = AgoraRTC.createClient({ mode: 'rtc', codec: 'vp8' });
      me.on('connection-state-change', (s, previous, reason) => {
        if (me !== client) return;
        connState = s; lastReason = reason || '';
        if (s === 'CONNECTED') { retries = 0; offerRetry(false); status('live'); return; }
        if (s === 'DISCONNECTED' && reason && reason !== 'LEAVE') { lost(reason); return; }
        status(s.toLowerCase());
      });
      me.on('user-published', (user, mediaType) => {
        const uid = parseInt(user.uid, 10);
        if (uid !== FRONT_UID && uid !== REAR_UID) return;  // not other spectators nor the link's headless page
        me.subscribe(user, mediaType).then(() => {
          if (me !== client) return;
          subscribed[(uid === FRONT_UID ? 'front' : 'rear') + ' ' + mediaType] = true;
          if (mediaType === 'video') {
            if (uid === REAR_UID) { $('rear-player').hidden = false; user.videoTrack.play('rear-player'); }
            else { placeholder(''); user.videoTrack.play('front-player'); }
          }
          if (mediaType === 'audio') { audioTracks[uid] = user.audioTrack; selectAudio(); }
        }).catch(err => status('subscribe failed: ' + (err.message || err), true));
      });
      me.on('user-unpublished', (user, mediaType) => {
        const uid = parseInt(user.uid, 10);
        if (uid !== FRONT_UID && uid !== REAR_UID) return;
        delete subscribed[(uid === FRONT_UID ? 'front' : 'rear') + ' ' + mediaType];
        if (mediaType === 'video') { if (uid === REAR_UID) $('rear-player').hidden = true; else placeholder('The rover stopped publishing video.'); }
        if (mediaType === 'audio') { delete audioTracks[uid]; selectAudio(); }
      });
      placeholder('Joining the rover channel…');
      me.join(video.appid, video.channel, video.rtcToken, parseInt(video.uid, 10) || null)
        .catch(err => { if (me === client) lost('join failed: ' + (err.code || err.message || err)); });
    }
    function snapshots(on) {  // a link without a spectator identity (the simulator): the operator process's frames
      $('cam').hidden = !on; $('front-player').hidden = on;
      if (on && !snapshotTimer) snapshotTimer = setInterval(() => { $('cam').src = '/frame.jpg?t=' + Date.now(); }, 250);
      if (!on && snapshotTimer) { clearInterval(snapshotTimer); snapshotTimer = null; }
    }
    // Every poll: join the ride's channel, re-join when a trial moves the connection to another channel, leave on disconnect.
    function sync(video, connected) {
      if (!video || typeof AgoraRTC === 'undefined') {
        if (client) leave();
        snapshots(!!connected);
        if (!connected) placeholder('Not connected.');
        status(!connected ? '' : video ? 'Agora client not loaded' : 'snapshots', !!video);
        return;
      }
      snapshots(false);
      const same = client && current && ['channel', 'uid', 'rtcToken'].every(k => current[k] === video[k]);
      if (same && hold) return;  // waiting to rejoin, or for the operator after another tab took the video
      if (hold && !same && current) { hold = false; retries = 0; }  // new credentials (a ride, a reconnect): join them
      if (switching || hold || same) return;
      switching = true;
      leave().then(() => join(video)).finally(() => { switching = false; });
    }
    $('videoRetry').onclick = () => { retries = 0; rejoin(); };
    $('front-placeholder').addEventListener('click', () => { if ($('front-placeholder').classList.contains('action')) { retries = 0; rejoin(); } });
    // The tab the operator is looking at takes the video back from another tab of this page.
    document.addEventListener('visibilitychange', () => { if (!document.hidden && hold && lastReason === 'UID_BANNED') { retries = 0; rejoin(); } });
    $('audio').onclick = () => {
      if (!audioTrack) return;
      if (audioPlaying) audioTrack.stop(); else audioTrack.play();
      audioPlaying = !audioPlaying;
      $('audio').textContent = audioPlaying ? 'Mute audio' : 'Unmute audio';
    };
    if (typeof AgoraRTC !== 'undefined' && AgoraRTC.setLogLevel) AgoraRTC.setLogLevel(2);
    function state() { return { state: connState, reason: lastReason, channel: current ? current.channel : null, uid: current ? current.uid : null, playing: Object.keys(subscribed), error: lastError }; }
    return { sync, state };
  })();

  /* ---------- Robot, mission and session ---------- */
  $('list').onclick = async () => {
    $('missionInfo').textContent = 'Listing missions…';
    const data = await api('/api/missions?bot=' + encodeURIComponent($('bot').value.trim()));
    missions = data.missions || [];
    $('mission').innerHTML = '<option value="">— choose —</option>' + missions.map(m => `<option value="${m.slug}">${m.slug} (${m.type}, ${(m.checkpoints || []).length} checkpoints)</option>`).join('');
    $('missionInfo').textContent = data.note || data.error || (missions.length ? `${missions.length} SDK-enabled mission(s).` : 'This bot has no SDK-enabled active missions; create one in the FrodoBots admin.');
    fillCheckpoints();
    if (PAGE_TRACK === 'open') autoMission();
  };
  // The Open track page has no mission picker: the ride opens on the rover's first mission with checkpoints, and its
  // last checkpoint is the GPS destination the models are given (the instruction says what to actually do).
  function autoMission() {
    const pick = missions.find(m => (m.checkpoints || []).length) || missions[0];
    if (!pick) return;
    if (!$('mission').value) { $('mission').value = pick.slug; fillCheckpoints(); }
    const cps = selectedCheckpoints(), last = cps.length ? cps[cps.length - 1].sequence : null;
    $('missionInfo').textContent = `Ride on ${$('mission').value}` + (last != null ? `, destination checkpoint #${last} (picked automatically).` : ' (picked automatically).');
  }
  function selectedCheckpoints() { const m = missions.find(x => x.slug === $('mission').value); return (m && m.checkpoints) || []; }
  function fillCheckpoints() {
    const cps = selectedCheckpoints();
    $('checkpoint').innerHTML = '<option value="">last' + (cps.length ? ` (#${cps[cps.length - 1].sequence})` : '') + '</option>' +
      cps.map(c => `<option value="${c.sequence}">#${c.sequence} · ${Number(c.latitude).toFixed(6)}, ${Number(c.longitude).toFixed(6)}</option>`).join('');
    RoverMap.setCheckpoints(cps, $('checkpoint').value);
  }
  $('mission').onchange = fillCheckpoints;
  $('checkpoint').onchange = () => RoverMap.setCheckpoints(selectedCheckpoints(), $('checkpoint').value);
  /* ---------- Open track instruction: typed before the session starts ---------- */
  const keep = { get(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch (e) { return fallback; } },
    set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* private window */ } } };
  const EXAMPLES = ['Drive to the nearest tree and stop next to it.', 'Return to your starting position.',
    'Turn around and drive to the nearest bench, then stop.', 'Follow the path to the next corner without touching the planters or kerbs, and stop.',
    'Go around the parked car and stop behind it.'];
  // The Open page's instruction list: one box per instruction, done in order (box 1 is #instruction).
  const MAX_INSTRUCTIONS = $('modelsA') ? 1 : 10;  // the Open comparison gives both policies one instruction
  let lastInstructionBox = null;
  const instructionBoxes = () => $('instructionList') ? [...$('instructionList').querySelectorAll('textarea')] : ($('instruction') ? [$('instruction')] : []);
  const allInstructions = () => instructionBoxes().map(t => t.value.trim()).filter(Boolean);
  function renumberInstructions() {
    instructionBoxes().forEach((t, i) => { t.closest('.instr').querySelector('.instr-n').textContent = String(i + 1); });
    if ($('addInstruction')) $('addInstruction').disabled = instructionBoxes().length >= MAX_INSTRUCTIONS || instructionBoxes()[0].disabled;
    keep.set('rc-rover-instruction-list', instructionBoxes().map(t => t.value));
  }
  function addInstructionBox(text) {
    if (instructionBoxes().length >= MAX_INSTRUCTIONS) return null;
    const row = document.createElement('div');
    row.className = 'instr';
    row.innerHTML = '<span class="instr-n"></span><textarea rows="2" placeholder="Then: return to your starting position."></textarea><button type="button" class="remove" title="Remove this instruction">×</button>';
    $('instructionList').appendChild(row);
    const box = row.querySelector('textarea');
    box.value = text || '';
    row.querySelector('.remove').onclick = () => { if (box.disabled) return; row.remove(); renumberInstructions(); box.dispatchEvent(new Event('input', { bubbles: true })); $('instruction').dispatchEvent(new Event('input', { bubbles: true })); };
    renumberInstructions();
    return box;
  }
  function renderInstructionSuggestions() {
    if (!$('instructionSugg')) return;
    const recent = keep.get('rc-rover-instructions', []).filter(t => !EXAMPLES.includes(t));
    $('instructionSugg').innerHTML = recent.concat(EXAMPLES).slice(0, 8).map(t => `<button type="button" data-text="${escHtml(t)}">${escHtml(t)}</button>`).join('');
    $('instructionSugg').querySelectorAll('[data-text]').forEach(b => { b.onclick = () => {
      if ($('instruction').disabled) return;
      const boxes = instructionBoxes();
      const box = (lastInstructionBox && boxes.includes(lastInstructionBox) && !lastInstructionBox.value.trim()) ? lastInstructionBox
        : boxes.find(t => !t.value.trim()) || (boxes.length < MAX_INSTRUCTIONS && $('instructionList') ? addInstructionBox('') : lastInstructionBox || boxes[0]);
      box.value = b.dataset.text; box.dispatchEvent(new Event('input', { bubbles: true })); box.focus();
    }; });
  }
  if ($('instruction')) {
    renderInstructionSuggestions();
    const list = $('instructionList') || $('instruction');
    list.addEventListener('keydown', e => { if (e.target.tagName === 'TEXTAREA' && e.key === 'Enter' && (e.metaKey || e.ctrlKey)) ($('abStartA') || $('start')).onclick(); });
    if ($('instructionList')) {
      list.addEventListener('focusin', e => { if (e.target.tagName === 'TEXTAREA') lastInstructionBox = e.target; });
      list.addEventListener('input', () => keep.set('rc-rover-instruction-list', instructionBoxes().map(t => t.value)));
      const saved = keep.get('rc-rover-instruction-list', []);
      if (saved.length) { $('instruction').value = saved[0] || ''; saved.slice(1).forEach(text => addInstructionBox(text)); }
      if ($('addInstruction')) $('addInstruction').onclick = () => { const box = addInstructionBox(''); if (box) box.focus(); };
      renumberInstructions();
    }
  }
  let sceneFor = null;
  function renderInstruction(s) {
    if (!$('instruction')) return;
    if (sceneFor !== s.bot) { sceneFor = s.bot; if (!$('scene').value) $('scene').value = keep.get('rc-rover-scene:' + (s.bot || ''), ''); }
    $('instruction').disabled = $('scene').disabled = !!s.running;
  }

  $('start').onclick = async () => {
    if (PAGE_TRACK === 'open' && !$('mission').value) {
      await $('list').onclick();
      if (!$('mission').value) { $('error').textContent = 'This rover has no SDK-enabled mission to ride on; create one in the FrodoBots admin.'; return; }
    }
    const body = { bot: $('bot').value.trim(), mission: $('mission').value, checkpoint: $('checkpoint').value, track: PAGE_TRACK || $('track').value, execute: $('execute').value === '1' };
    if ($('instruction')) {  // the Open track page: the models get the instruction typed here
      const text = $('instruction').value.trim(), scene = $('scene').value.trim();
      if (!text) { $('error').textContent = 'Write the instruction for the models first.'; $('instruction').focus(); return; }
      keep.set('rc-rover-instructions', [text].concat(keep.get('rc-rover-instructions', []).filter(t => t !== text)).slice(0, 6));
      keep.set('rc-rover-scene:' + body.bot, scene);
      Object.assign(body, { instruction: text, scene });
      renderInstructionSuggestions();
    }
    const data = await api('/api/start', body);
    $('error').textContent = data.error || '';
  };

  /* ---------- Router and model: the URLs the operator pastes ---------- */
  let endpointsFilled = false;
  function renderEndpoints(s) {
    const ep = s.endpoints || {};
    if (!endpointsFilled && ep.api_url) {  // fill once; afterwards the fields hold what the operator typed
      $('routerUrl').value = ep.api_url; $('policyUrl').value = ep.policy_server_url || ''; endpointsFilled = true;
    }
    const parts = [`Router <b>${escHtml(ep.api_url || '—')}</b> ${s.router_ok ? '<span class="ok">reachable</span>' : '<span class="err">not reachable</span>'}`];
    parts.push(ep.client_token ? 'client token <span class="ok">set</span>' : 'client token <span class="err">missing</span> (COLOSSEUM_CLIENT_TOKEN in .env or token in robot.yaml)');
    if (PAGE_TRACK === 'open' || ep.policy_server_url) {
      parts.push(ep.policy_server_url ? `models on <b>${escHtml(ep.policy_server_url)}</b>` : '<span class="err">no Policy Server: paste its URL</span>');
      const keys = ep.llm_providers || [];
      parts.push(keys.length ? `LLM keys offered: <b>${keys.map(escHtml).join(', ')}</b>` : '<span class="err">no LLM keys (OPENAI_API_KEY / ANTHROPIC_API_KEY in .env)</span>');
    } else parts.push('remote inference');
    $('endpointInfo').innerHTML = parts.join(' · ');
    $('applyEndpoints').disabled = !!s.running;
  }
  $('applyEndpoints').onclick = async () => {
    const data = await api('/api/endpoints', { router: $('routerUrl').value, policy: $('policyUrl').value });
    if (data.error) { $('error').textContent = data.error; return; }
    $('error').textContent = '';
    $('routerUrl').value = data.api_url; $('policyUrl').value = data.policy_server_url || '';
  };
  ['routerUrl', 'policyUrl'].forEach(id => $(id).addEventListener('keydown', e => { if (e.key === 'Enter') $('applyEndpoints').onclick(); }));
  $('abort').onclick = () => api('/api/abort', {});
  $('bot').addEventListener('change', () => { $('bot').value = botSlug($('bot').value); });
  $('bot').addEventListener('keydown', e => { if (e.key === 'Enter' && !$('connectBtn').hidden) $('connectBtn').onclick(); });
  $('connectBtn').onclick = async () => { $('bot').value = botSlug($('bot').value); const data = await api('/api/connect', { bot: $('bot').value }); if (data.error) $('error').textContent = data.error; else setTimeout(() => $('list').onclick(), 500); };
  $('disconnectBtn').onclick = async () => { clearDriveState(); const data = await api('/api/disconnect', {}); if (data.error) $('error').textContent = data.error; };
  $('stop').onclick = () => api('/api/stop', {});
  $('send').onclick = () => api('/api/answer', { value: $('answer').value }).then(() => { $('answer').value = ''; });
  $('answer').addEventListener('keydown', e => { if (e.key === 'Enter') $('send').onclick(); });
  $('follow').onchange = function () { RoverMap.setFollow(this.checked); };
  $('clearTrail').onclick = () => RoverMap.clearTrail();

  function renderPrompt(p) {
    $('promptCard').hidden = !p || OpenTrack.handles(p, state); if ($('promptCard').hidden) return;
    if (p.id === lastPrompt) return; lastPrompt = p.id;
    $('promptText').textContent = p.prompt; $('choices').innerHTML = ''; $('freeText').hidden = !!p.options;
    (p.options || []).forEach(o => { const b = document.createElement('button'); b.textContent = o.label; b.className = 'primary'; b.onclick = () => api('/api/answer', { value: o.value }); $('choices').appendChild(b); });
    if (!p.options) $('answer').focus();
  }
  function renderResults(all) {
    const rows = (all || []).filter(r => sameTrack(r.track));  // each page lists its own track's evaluations
    if (!rows.length) { $('results').textContent = PAGE_TRACK ? `No ${TRACK_NAMES[PAGE_TRACK]} results yet.` : 'No results yet.'; return; }
    $('results').innerHTML = '<table><tr><th>When</th><th>Evaluation</th><th>Task</th><th>Score</th><th>Status</th></tr>' + rows.map(r => {
      const score = Object.entries(r.outcomes || {}).map(([side, o]) => `${side}: ${o.success ? 'success' : 'no'} (${Math.round((o.partial_success || 0) * 4)}/4)`).join('<br>');
      const status = r.submitted ? '<span class="ok">submitted</span>' + (r.uploaded.length ? ', dataset uploaded' : ', upload pending') : '<span class="muted">in progress</span>';
      return `<tr><td>${r.when}</td><td><span class="chip">${r.track}</span><br><small>${r.id || ''}</small></td><td>${r.task || ''}${r.goal && r.goal.mission_slug ? `<br><small class="muted">mission ${r.goal.mission_slug}${r.goal.checkpoint ? ' · checkpoint ' + r.goal.checkpoint : ''}</small>` : ''}</td><td>${score || '—'}</td><td>${status}</td></tr>`; }).join('') + '</table>';
  }
  function renderMap(t, goal) {
    RoverMap.setGoal(goal);
    const lat = t ? Number(t.latitude) : NaN, lng = t ? Number(t.longitude) : NaN;
    const fix = isFinite(lat) && isFinite(lng) && (Math.abs(lat) > 1e-9 || Math.abs(lng) > 1e-9);
    if (!fix) { $('mapInfo').textContent = t ? 'No GPS fix yet (rover reports 0, 0).' : 'Waiting for a GPS fix…'; return; }
    RoverMap.updateRover(lat, lng, Number(t.heading_deg));
    const target = RoverMap.target();
    const parts = [`Rover at ${lat.toFixed(6)}, ${lng.toFixed(6)}`, `heading ${Math.round(t.heading_deg)}°`, `speed ${t.speed}`];
    if (target) parts.push(`<b>${Math.round(distanceM(lat, lng, target.lat, target.lng))} m</b> to ${target.label}`);
    if (t.age_s > 5) parts.push(`<span class="err">telemetry ${t.age_s}s old</span>`);
    $('mapInfo').innerHTML = parts.join(' · ');
  }
  function renderDrive(s) {
    pads.forEach(pad => { pad.disabled = !s.manual || aiDriving(s); });
    $('halt').disabled = !(s.manual || s.trial);
    $('lamp').disabled = !s.manual || aiDriving(s);
    if (!s.manual || aiDriving(s)) clearDriveState();
    if (lamp !== s.lamp) { lamp = s.lamp; renderLamp(); }
    if (s.drive_error) feedback(s.drive_error, true, true);
    else if (!$('driveStatus').textContent || $('driveStatus').dataset.auto) {
      $('driveStatus').dataset.auto = '1';
      $('driveStatus').className = 'muted';
      $('driveStatus').textContent = s.trial ? 'A trial is driving the rover; STOP aborts the trial.' :
        s.manual ? 'Manual control: hold a key or pad; release to stop.' : 'Connect to a rover to drive it.';
    }
  }
  /* ---------- Diagnostics (what to look at when a trial fails) ---------- */
  const fpsMemo = {};
  function fpsOf(camera, count) {  // frames per second reaching the policy, from the link's counter between polls
    const now = performance.now(), m = fpsMemo[camera] || (fpsMemo[camera] = { count, at: now, fps: null });
    if (count < m.count) { m.count = count; m.at = now; m.fps = null; }  // a new channel reset the counter
    else if (now - m.at >= 2000) { m.fps = (count - m.count) / ((now - m.at) / 1000); m.count = count; m.at = now; }
    return m.fps;
  }
  function ageCell(age, limit) { return age === null || age === undefined ? '<span class="bad">none</span>' : `<span class="${age > limit ? 'bad' : ''}">${age}s old</span>`; }
  function renderDiagnostics(s) {
    $('events').textContent = (s.events || []).join('\n'); $('events').scrollTop = $('events').scrollHeight;
    const d = s.diagnostics;
    if (!d) { $('diag').className = 'muted'; $('diag').textContent = s.connected ? 'This link reports no stream details.' : 'Connect to a rover to see stream health.'; return; }
    const v = RoverVideo.state(), rtm = d.rtm || {}, rows = [];
    rows.push(['Link', `${d.transport || ''} · ${d.started ? 'streaming' : '<span class="bad">not streaming</span>'} · ${d.mission ? 'ride ' + d.mission : 'preview'} · channel ${d.channel || '—'}`]);
    Object.entries(d.frames || {}).forEach(([camera, f]) => {
      const fps = fpsOf(camera, f.count || 0);
      rows.push([camera.replace('_image', ' camera'), `${f.count || 0} frames · newest ${ageCell(f.age_s, 2)}${fps === null ? '' : ' · ' + fps.toFixed(1) + ' fps to the policy'}`]);
    });
    rows.push(['Telemetry', d.telemetry ? `${d.telemetry.count ?? '?'} reports · newest ${ageCell(d.telemetry.age_s, 3)}` : '<span class="bad">none received</span>']);
    const publishers = rtm.publishers || [];
    rows.push(['Rover publishing', publishers.length ? publishers.map(u => u == 1000 ? 'front (1000)' : u == 1001 ? 'rear (1001)' : u).join(', ') : '<span class="bad">nothing</span>']);
    rows.push(['Commands (RTM)', rtm.ready ? `logged in · ${rtm.dispatched || 0} sent, ${rtm.delivered || 0} delivered, ${rtm.failed || 0} failed${rtm.last_error ? ' · <span class="bad">' + rtm.last_error + '</span>' : ''}` : '<span class="bad">not logged in</span>' + (rtm.rtc_error ? ' · ' + rtm.rtc_error : '')]);
    rows.push(['This page\'s video', v.channel ? `${v.state || 'joining'} on ${v.channel} · ${v.playing.length ? v.playing.join(', ') : 'no tracks yet'}${v.error ? ' · <span class="bad">' + v.error + '</span>' : ''}` : 'not joined']);
    if (d.errors && d.errors.length) rows.push(['Headless page errors', d.errors.slice(-3).map(e => `<span class="bad">${e}</span>`).join('<br>')]);
    if (d.error) rows.push(['Link error', `<span class="bad">${d.error}</span>`]);
    $('diag').className = 'diag';
    $('diag').innerHTML = '<table>' + rows.map(([k, val]) => `<tr><td>${k}</td><td>${val}</td></tr>`).join('') + '</table>';
  }
  $('copyDiag').onclick = async () => {
    try {
      const dump = await api('/api/diagnostics');
      dump.page_video = RoverVideo.state();
      await navigator.clipboard.writeText(JSON.stringify(dump, null, 2));
      $('copyDiag').textContent = 'Copied'; setTimeout(() => { $('copyDiag').textContent = 'Copy diagnostics'; }, 1500);
    } catch (e) { $('error').textContent = 'Copy failed: ' + (e.message || e); }
  };

  /* ---------- Open track comparison (A vs B, run back to back) ---------- */
  // The flow's questions become steps: instruction, Trial A, drive back, Trial B, compare, submitted.
  // Not blind: the operator picks the evaluation, so each side's model is shown as soon as it loads.
  const OpenTrack = (function () {
    const STEPS = ['Instruction', 'Trial A', 'Drive back', 'Trial B', 'Compare', 'Submitted'];
    const HANDLED = ['instruction', 'scene', 'restore', 'confirm', 'score', 'difficulty', 'preference', 'feedback', 'continue'];
    const MODELS = { 'gpt-6.2-astra': 'GPT-6.2 Astra', 'claude-opus-5-5': 'Claude Opus 5.5' };
    const RUBRIC = [['0', 'No progress'], ['1', 'Left the start area toward the goal'], ['2', 'Substantial progress'],
      ['3', 'Reached the destination without completing (no done, contact or help)'], ['4', 'Full success: declared done there, no collision or help']];
    const OUTCOMES = { 'policy stopped': 'Policy ended the run (done or gave up)', 'time limit': 'Hit the time limit', aborted: 'Aborted by the operator' };
    const NEAR_M = 5;
    let rendered = '', queued = {}, preference = null, nextLeg = null;
    const esc = text => String(text == null ? '' : text).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    const answer = value => api('/api/answer', { value });
    const store = { get(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch (e) { return fallback; } },
      set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* private window */ } } };

    function modelName(c, side) {
      const s = c.sides[side];
      if (s.model) return MODELS[s.model] || s.model;
      return s.provider ? s.provider + ' model (loading)' : 'Loads when the trial starts';
    }
    function chip(c, side) { return `<span class="side${side}"><span class="side-chip">Trial ${side}</span></span> <span class="model">${esc(modelName(c, side))}</span>`; }
    function step(s) {
      const c = s.comparison, p = s.pending;
      if (!c || s.session_track !== 'open') return null;
      if (p && HANDLED.includes(p.kind)) {
        if (p.kind === 'instruction' || p.kind === 'scene') return { key: 'instruction', stage: 0 };
        if (p.kind === 'restore') return { key: 'ready', side: p.side, stage: p.side === 'B' ? 2 : 1 };
        if (p.kind === 'confirm') return { key: 'confirm', side: c.side, stage: c.side === 'B' ? 3 : 1 };
        if (p.kind === 'score') return { key: 'score', side: p.side, stage: p.side === 'B' ? 3 : 1 };
        if (p.kind === 'difficulty') return { key: 'difficulty', stage: 1 };
        if (p.kind === 'preference' || p.kind === 'feedback') return { key: 'compare', stage: 4 };
        if (p.kind === 'continue') return { key: 'done', stage: 5 };
      }
      if (p) return null;  // an unexpected question: the generic prompt card shows it
      if (!s.running) return c.submitted ? { key: 'finished', stage: 5 } : null;  // the session has ended
      if (s.trial) return { key: 'running', side: c.side, stage: c.side === 'B' ? 3 : 1 };
      if (c.submitted) return { key: 'uploading', stage: 5 };
      if (c.side) return { key: 'working', side: c.side, stage: c.side === 'B' ? 3 : 1 };
      return { key: 'starting', stage: 0 };
    }
    function handles(p, s) { return !!(p && s && s.session_track === 'open' && s.comparison && HANDLED.includes(p.kind)); }
    function fix(s) {
      const t = s.telemetry; if (!t) return null;
      const lat = Number(t.latitude), lng = Number(t.longitude);
      return isFinite(lat) && isFinite(lng) && (Math.abs(lat) > 1e-9 || Math.abs(lng) > 1e-9) ? [lat, lng] : null;
    }
    function destination(c) {
      const g = c.destination;
      if (g && isFinite(g.latitude)) return { lat: g.latitude, lng: g.longitude, label: g.checkpoint ? 'checkpoint ' + g.checkpoint : 'the goal' };
      const d = RoverMap.destinationInfo();
      return d ? { lat: d.lat, lng: d.lng, label: 'checkpoint ' + d.sequence } : null;
    }
    function suggestions() {
      const d = RoverMap.destinationInfo();
      const where = !d ? 'to the destination checkpoint' : d.isStart ? `back to the start (checkpoint ${d.sequence})` : `to checkpoint ${d.sequence}`;
      const made = [`Drive ${where} and stop there.`, `Drive ${where}, staying on the paved path, and stop there.`,
        `Drive ${where} without touching the planters or kerbs, and stop.`, `Drive ${where}, giving people and scooters room, and stop there.`];
      const recent = store.get('rc-rover-instructions', []).filter(text => !made.includes(text));
      return made.concat(recent).slice(0, 8);
    }
    function otherLeg() {  // out and back: the next comparison drives to the other end of the route
      const d = RoverMap.destinationInfo();
      if (!d) return null;
      const others = d.all.filter(cp => cp.lat !== d.lat || cp.lng !== d.lng);
      return others.length ? Math.max(...others.map(cp => cp.sequence)) : null;
    }
    function figures(c, side) {
      const v = c.sides[side], rows = [];
      rows.push(['Score', v.score == null ? '—' : `<b>${v.score}/4</b>`]);
      rows.push(['How it ended', esc(OUTCOMES[v.outcome] || v.outcome || '—')]);
      rows.push(['Time', v.seconds == null ? '—' : `${Math.round(v.seconds)} s`]);
      rows.push(['Distance driven', v.driven_m == null ? '—' : `${v.driven_m} m`]);
      rows.push(['Left to the destination', v.goal_m == null ? '—' : `${v.goal_m} m` + (v.start_goal_m != null ? ` <small class="muted">(started ${v.start_goal_m} m away)</small>` : '')]);
      return '<table>' + rows.map(([k, val]) => `<tr><td>${k}</td><td>${val}</td></tr>`).join('') + '</table>';
    }

    function body(st, s) {
      const c = s.comparison, side = st.side;
      switch (st.key) {
        case 'instruction': {
          const scene = store.get('rc-rover-scene:' + (s.bot || ''), '');
          const d = destination(c);
          return `<div class="lead">Write what the rover should do, in English, such as “Drive to the tree and stop next to it”. Both models get the same instruction and start from the same place; the Router picks which runs first.</div>
            <label>Instruction<textarea id="abInstruction" placeholder="Drive to the tree on the left and stop next to it."></textarea></label>
            <div class="sugg">${suggestions().map(t => `<button type="button" data-text="${esc(t)}">${esc(t)}</button>`).join('')}</div>
            <label>Scene<input id="abScene" value="${esc(scene)}" placeholder="Wuhan plaza, paved, pedestrians and scooters, hedge planters with kerbs"></label>
            <div class="muted">Destination: ${d ? esc(d.label) : 'the checkpoint chosen below'}${d && fix(s) ? ` · ${Math.round(distanceM(fix(s)[0], fix(s)[1], d.lat, d.lng))} m from the rover` : ''}.</div>
            <div class="row"><button class="primary big" id="abBegin">Start comparison</button></div>`;
        }
        case 'ready':
          if (side === 'B') return `<div>${chip(c, 'B')}</div>
            <div class="lead">Drive the rover back to where Trial A started, facing the route, with the d-pad or WASD (the Drive card). Look at the camera at every move; never trust GPS alone.</div>
            <div class="figures"><div><small>From Trial A's start</small><span id="abBack" class="timer">—</span></div><div><small>To the destination</small><span id="abGoal">—</span></div></div>
            <div class="checklist"><span>☐ Back at Trial A's start (the blue dot), facing the route</span><span>☐ Nobody in the rover's way</span></div>
            <div class="row"><button class="primary big" id="abGo">Start Trial B</button></div>`;
          return `<div>${chip(c, 'A')}</div>
            <div class="lead">Check the rover is at the start, facing the route.</div>
            <div class="figures"><div><small>To the destination</small><span id="abGoal">—</span></div></div>
            <div class="checklist"><span>☐ Rover at the start, facing the route</span><span>☐ Nobody in the rover's way</span></div>
            <div class="row"><button class="primary big" id="abGo">Start Trial A</button></div>`;
        case 'confirm':
          return `<div>${chip(c, side)}</div><div class="lead"><b>The rover is about to drive.</b> Keep its path clear; STOP aborts the trial.</div>
            <div class="row"><button id="abCancel">Cancel</button><button class="primary big" id="abConfirm">Start</button></div>`;
        case 'running':
          return `<div>${chip(c, side)}</div>
            <div class="figures"><div><small>Running for</small><span id="abTimer" class="timer">—</span></div><div><small>To the destination</small><span id="abGoal">—</span></div><div><small>Driven</small><span id="abDriven">—</span></div></div>
            <div class="row"><button class="danger kill" id="abStop">STOP · abort Trial ${side}</button></div>`;
        case 'working':
          return `<div>${chip(c, side)}</div><div class="muted" id="abWork">Working…</div>`;
        case 'score':
          return `<div>${chip(c, side)}</div><div class="lead">How did Trial ${side} do?</div>${figures(c, side)}
            <div class="rubric">${RUBRIC.map(([v, text]) => `<button type="button" data-score="${v}"><b>${v}</b><small>${esc(text)}</small></button>`).join('')}</div>`;
        case 'difficulty':
          return `<div class="lead">How hard is this instruction here? 1 is easiest, 10 hardest. Asked once per comparison.</div>
            <div class="scale10">${Array.from({ length: 10 }, (_, i) => `<button type="button" data-difficulty="${i + 1}">${i + 1}</button>`).join('')}</div>`;
        case 'compare':
          return `<div class="lead">Which trial was better? First by the score, then by how cleanly and safely it drove, then by time.</div>
            <div class="vs"><div class="side sideA">${chip(c, 'A')}${figures(c, 'A')}</div><div class="side sideB">${chip(c, 'B')}${figures(c, 'B')}</div></div>
            <div class="pref"><button type="button" class="pa" data-pref="A">A was better</button><button type="button" data-pref="tie">About the same</button><button type="button" class="pb" data-pref="B">B was better</button></div>
            <label>Feedback (optional)<textarea id="abFeedback" placeholder="What each did: hesitations, close passes, how it handled people."></textarea></label>
            <div class="row"><button class="primary big" id="abSubmit" disabled>Submit comparison</button></div>`;
        case 'uploading':
          return `<div class="lead ok">Submitted. Uploading the recordings…</div><div class="muted" id="abUpload"></div>`;
        case 'done':
        case 'finished': {
          const leg = otherLeg(), ended = st.key === 'finished';
          const again = ended ? `<button id="abAgain">New comparison, same destination</button>` : `<button id="abFinish">Finish</button>`;
          return `<div class="lead ok">Submitted: ${esc(modelName(c, 'A'))} (A) vs ${esc(modelName(c, 'B'))} (B), preference ${esc(c.preference === 'tie' ? 'about the same' : c.preference || '—')}.</div>
            <div class="vs"><div class="side sideA">${chip(c, 'A')}${figures(c, 'A')}</div><div class="side sideB">${chip(c, 'B')}${figures(c, 'B')}</div></div>
            <div class="row">${leg ? `<button class="primary big" id="abNext" data-leg="${leg}">Next comparison: other leg (to checkpoint ${leg})</button>` : ''}${again}</div>`;
        }
        default:
          return '<div class="muted">Starting the comparison…</div>';
      }
    }

    function wire(st, s) {
      const p = s.pending;
      const on = (id, fn) => { const el = $(id); if (el) el.onclick = fn; };
      document.querySelectorAll('#abBody [data-text]').forEach(b => { b.onclick = () => { $('abInstruction').value = b.dataset.text; $('abInstruction').focus(); }; });
      on('abBegin', () => {
        const text = $('abInstruction').value.trim(), scene = $('abScene').value.trim();
        if (!text) { $('abInstruction').focus(); return; }
        store.set('rc-rover-scene:' + (s.bot || ''), scene);
        store.set('rc-rover-instructions', [text].concat(store.get('rc-rover-instructions', []).filter(t => t !== text)).slice(0, 6));
        queued.scene = scene || '—';
        $('abBegin').disabled = true;
        if (state.pending && state.pending.kind === 'scene') { answer(queued.scene); delete queued.scene; } else answer(text);
      });
      on('abGo', () => { $('abGo').disabled = true; answer(''); });
      on('abConfirm', () => { $('abConfirm').disabled = true; answer('y'); });
      on('abCancel', () => answer('n'));
      on('abStop', () => api('/api/abort', {}));
      document.querySelectorAll('#abBody [data-score]').forEach(b => { b.onclick = () => { b.parentNode.querySelectorAll('button').forEach(x => { x.disabled = true; }); answer(b.dataset.score); }; });
      document.querySelectorAll('#abBody [data-difficulty]').forEach(b => { b.onclick = () => { b.parentNode.querySelectorAll('button').forEach(x => { x.disabled = true; }); answer(b.dataset.difficulty); }; });
      preference = null;
      document.querySelectorAll('#abBody [data-pref]').forEach(b => { b.onclick = () => {
        preference = b.dataset.pref;
        document.querySelectorAll('#abBody [data-pref]').forEach(x => x.classList.toggle('sel', x === b));
        $('abSubmit').disabled = false;
      }; });
      on('abSubmit', () => {
        if (!preference) return;
        $('abSubmit').disabled = true;
        queued.feedback = $('abFeedback').value.trim();
        if (state.pending && state.pending.kind === 'feedback') { answer(queued.feedback); delete queued.feedback; } else answer(preference);
      });
      // While the session asks to continue, answering no ends it and render() starts the next one;
      // once it has ended, the next session starts straight away.
      on('abNext', () => { nextLeg = $('abNext').dataset.leg; if (s.running) answer('n'); });
      on('abAgain', () => { nextLeg = $('checkpoint').value || 'same'; });
      on('abFinish', () => answer('n'));
    }

    function tick(st, s) {  // the live figures, refreshed on every poll without redrawing the step
      const c = s.comparison, here = fix(s), d = destination(c);
      if ($('abGoal')) $('abGoal').textContent = here && d ? Math.round(distanceM(here[0], here[1], d.lat, d.lng)) + ' m' : '—';
      if ($('abTimer')) { const v = c.sides[st.side]; $('abTimer').textContent = v && v.seconds != null ? Math.round(v.seconds) + ' s' : '—'; }
      if ($('abDriven')) { const v = c.sides[st.side]; $('abDriven').textContent = v && v.driven_m != null ? v.driven_m + ' m' : '—'; }
      if ($('abBack')) {
        const start = c.sides.A.start;
        if (here && start) {
          const m = distanceM(here[0], here[1], start[0], start[1]);
          $('abBack').textContent = m.toFixed(1) + ' m'; $('abBack').className = 'timer ' + (m <= NEAR_M ? 'near' : 'far');
        } else $('abBack').textContent = start ? 'no GPS fix' : 'Trial A start unknown';
      }
      if ($('abWork')) $('abWork').textContent = (s.log || []).slice(-1)[0] || 'Working…';
      if ($('abUpload')) $('abUpload').textContent = c.upload ? 'Uploading dataset ' + c.upload : '';
    }

    function render(s) {
      const card = $('abCard'), st = step(s);
      // The next leg starts once the session that submitted the last comparison has ended.
      if (nextLeg && !s.running) {
        const leg = nextLeg === 'same' ? '' : nextLeg; nextLeg = null;
        $('track').value = 'open';
        if (leg) { $('checkpoint').value = leg; $('checkpoint').onchange(); }
        rendered = '';
        api('/api/start', { bot: $('bot').value.trim(), mission: $('mission').value, checkpoint: leg, track: 'open', execute: $('execute').value === '1' })
          .then(data => { if (data.error) $('error').textContent = data.error; });
        return;
      }
      if (!st) {
        card.hidden = true; rendered = '';
        RoverMap.setComparison(s.comparison && s.session_track === 'open' ? s.comparison.sides : null);
        return;
      }
      card.hidden = false;
      const c = s.comparison, p = s.pending;
      // Answers typed on an earlier step go to the follow-up question as soon as it is asked.
      if (p && p.kind === 'scene' && 'scene' in queued) { answer(queued.scene); delete queued.scene; }
      if (p && p.kind === 'feedback' && 'feedback' in queued) { answer(queued.feedback); delete queued.feedback; }
      $('abSteps').innerHTML = STEPS.map((name, i) => `<span class="${i < st.stage ? 'done' : i === st.stage ? 'now' : ''}">${name}</span>`).join('');
      // One drawing per step: the scene question follows the instruction, and feedback follows the
      // preference, on the same form, so a new question id alone must not wipe what was typed.
      const key = st.key + '|' + (st.side || '');
      if (key !== rendered) {
        rendered = key;
        $('abBody').innerHTML = body(st, s);
        wire(st, s);
      }
      tick(st, s);
      RoverMap.setComparison(c.sides);
    }
    return { render, handles };
  })();

  /* ---------- Open page: 1 rover · 2 Policy A and B · 3 instruction · 4 run A, reset, run B · 5 compare ---------- */
  const AiDrivers = (function () {
    if (!$('modelsA')) return { render() {} };
    const STATUS = { starting: 'Starting', looking: 'Getting a picture', thinking: 'Thinking', driving: 'Driving', settling: 'Stopped', waiting: 'Still', ended: 'Ended' };
    const OUTCOME = { done: ['Done', 'good'], give_up: ['Gave up', 'badc'], stopped: ['Stopped', ''], limit: ['Limit reached', 'badc'], error: ['Error', 'badc'] };
    const RIDE = { starting: 'Opening the ride', driving: 'Riding', ending: 'Ending the ride', reconnecting: 'Ride ended', ended: 'Ride ended', error: 'Failed' };
    const TAGS = { reject: 'Rejected', info: 'Info', error: 'Error', end: 'End' };
    const PROVIDER_NAMES = { anthropic: 'Anthropic', openai: 'OpenAI', google: 'Google' };
    const STEPS = ['step1', 'step2', 'step3', 'step4', 'step5'];
    const SIDES = ['A', 'B'];
    let built = '', pictureSeq = 0, logKey = '', notice = '', scoredFor = '', preference = null;
    const picked = { A: keep.get('rc-ab-a', ''), B: keep.get('rc-ab-b', '') };
    let scores = { A: { success: null, partial: null }, B: { success: null, partial: null } };
    const comparison = s => (s && s.ab) || null;
    const fixed = s => !!(comparison(s) && comparison(s).phase !== 'submitted');  // the pair and instruction are set
    const driver = (s, id) => (((s.harness || {}).drivers) || []).find(d => d.id === id);
    function keyState(d) {  // ok | bad | checking | missing
      if (!d || !d.key_set) return 'missing';
      return !d.check ? 'checking' : d.check.ok ? 'ok' : 'bad';
    }
    function keyLine(d) {
      const k = keyState(d);
      if (k === 'missing') return [`${d.env_key} is empty in the client .env`, 'err'];
      if (k === 'bad') return [d.check.error, 'err'];
      if (k === 'checking') return [`${d.env_key} set · checking…`, ''];
      return [`${d.env_key} works · model found`, 'ok'];
    }
    function build(drivers) {
      const key = JSON.stringify(drivers.map(d => [d.id, d.label, d.model, d.provider, d.env_key]));
      if (key === built) return;
      built = key;
      for (const side of SIDES) {
        $('models' + side).innerHTML = drivers.map(d => `<button type="button" class="model-opt" role="radio" data-model="${escHtml(d.id)}">
          <b>${escHtml(d.label)}</b><small>${escHtml(PROVIDER_NAMES[d.provider] || d.provider)} · <span class="kbd">${escHtml(d.model)}</span></small>
          <small class="keyline"></small></button>`).join('');
        $('models' + side).querySelectorAll('[data-model]').forEach(b => {
          b.onclick = () => { if (fixed(state)) return; picked[side] = b.dataset.model; keep.set('rc-ab-' + side.toLowerCase(), picked[side]); notice = ''; render(state); };
        });
      }
    }
    async function post(path, body) {
      const data = await api(path, body || {});
      if (data.error) { notice = data.error; render(state); }
      return data;
    }
    $('abStartA').onclick = async () => {
      const s = state, a = driver(s, picked.A), b = driver(s, picked.B), text = allInstructions()[0] || '';
      const steps = Number($('maxSteps').value), minutes = Number($('maxMinutes').value);
      const bad = [a, b].find(d => d && (keyState(d) === 'missing' || keyState(d) === 'bad'));
      const why = !(s.link_phase === 'connected' && s.manual) ? ['Connect the rover first (step 1).', $('bot')]
        : !a || !b ? ['Choose Policy A and Policy B (step 2).'] : a.id === b.id ? ['Policy A and Policy B must be different models (step 2).']
        : bad ? [`${bad.label}: ${keyLine(bad)[0]}`] : !text ? ['Write the instruction (step 3).', $('instruction')]
        : !(steps >= 5 && steps <= 200) ? ['Max steps must be between 5 and 200 (step 4).', $('maxSteps')]
        : !(minutes >= 1 && minutes <= 60) ? ['Max minutes must be between 1 and 60 (step 4).', $('maxMinutes')]
        : !s.router_ready ? ['This page has no client token or Router URL, so it cannot run a comparison.'] : null;
      if (why) { notice = why[0]; render(s); if (why[1]) why[1].focus(); return; }
      keep.set('rc-rover-instructions', [text].concat(keep.get('rc-rover-instructions', []).filter(t => t !== text)).slice(0, 6));
      keep.set('rc-rover-limits', { steps, minutes });
      renderInstructionSuggestions();
      notice = ''; $('abStartA').disabled = true;
      await post('/api/ab/start', { model_a: a.id, model_b: b.id, instruction: text, scene: $('abScene').value.trim(), max_steps: steps, max_minutes: minutes });
    };
    $('abStartB').onclick = async () => { $('abStartB').disabled = true; notice = ''; await post('/api/ab/run_b'); };
    $('abStop').onclick = $('aiStop').onclick = () => api('/api/harness/stop', {});
    $('abDiscard').onclick = async () => {
      if (!confirm('Discard this comparison? Nothing is sent to the leaderboard.')) return;
      notice = ''; await post('/api/ab/discard');
    };
    $('abRetry').onclick = () => post('/api/ab/retry');
    document.querySelectorAll('[data-score-side]').forEach(b => b.onclick = () => {
      const sc = scores[b.dataset.scoreSide];
      sc.success = b.dataset.success === 'true';
      if (sc.success) sc.partial = 100; else if (sc.partial === 100) sc.partial = null;
      render(state);
    });
    document.querySelectorAll('[data-partial-side]').forEach(b => b.onclick = () => { scores[b.dataset.partialSide].partial = Number(b.dataset.partial); render(state); });
    SIDES.forEach(side => $('abPartial' + side).addEventListener('input', e => {
      const v = Number(e.target.value);
      scores[side].partial = e.target.value === '' || !(v >= 0 && v <= 100) ? null : v;
      render(state);
    }));
    document.querySelectorAll('[data-pref]').forEach(b => b.onclick = () => { preference = b.dataset.pref; render(state); });
    $('abSubmit').onclick = async () => {
      $('abSubmit').disabled = true; notice = '';
      const body = { preference, comment: $('abComment').value, scores: {} };
      SIDES.forEach(side => { body.scores[side] = { success: scores[side].success, partial: scores[side].success ? 100 : scores[side].partial }; });
      await post('/api/ab/submit', body);
    };
    const limits = keep.get('rc-rover-limits', null);
    if (limits) { $('maxSteps').value = limits.steps; $('maxMinutes').value = limits.minutes; }
    if ($('abScene')) $('abScene').value = keep.get('rc-ab-scene', '');
    $('abScene').addEventListener('input', () => keep.set('rc-ab-scene', $('abScene').value));
    function renderStages(ride, run) {
      const stages = run ? run.stages : (ride.instructions || [ride.instruction]).map((text, i) => ({ instruction: text, status: i ? 'pending' : 'active' }));
      const marks = { done: '✓', active: '▶', pending: String.fromCharCode(183), failed: '✗' };
      const html = (stages || []).map(st => `<li class="${escHtml(st.status)}"><span class="mark">${marks[st.status] || ''}</span>` +
        `<div>${escHtml(st.instruction)}` + (st.status === 'done' ? `<small>done at step ${st.step} · ${st.t} s · ${escHtml(st.note || '')}</small>` : '') +
        (st.status === 'failed' ? '<small>not completed</small>' : '') + '</div></li>').join('');
      if ($('aiStages').innerHTML !== html) $('aiStages').innerHTML = html;
    }
    const num = (v, digits) => (v >= 0 ? '+' : '') + Number(v).toFixed(digits);
    function args(e) {
      const a = e.arguments || {};
      if (e.tool === 'drive') return `forward ${num(a.forward, 2)} · turn ${num(a.turn, 2)} · ${Number(a.seconds).toFixed(1)} s`;
      if (e.tool === 'look') return `${a.camera} camera${a.wait_seconds ? ` · wait ${a.wait_seconds} s` : ''}`;
      return '';
    }
    function renderLog(log) {
      const key = log.length + ':' + (log.length ? log[log.length - 1].t + log[log.length - 1].kind : '');
      if (key === logKey) return;
      logKey = key;
      $('aiLog').innerHTML = log.slice().reverse().map(e => {
        const tag = e.kind === 'decision' ? e.tool.replace('_', ' ') : (TAGS[e.kind] || e.kind);
        const meta = [`step ${e.step}`, `${e.t} s`].concat(e.latency_s != null ? [`answered in ${e.latency_s} s`] : []).join(' · ');
        const line = e.kind === 'decision' ? args(e) : '';
        return `<li class="${escHtml(e.kind)}"><div><div class="tag">${escHtml(tag)}</div><div class="meta">${meta}</div></div>` +
          `<div>${line ? `<div class="args">${escHtml(line)}</div>` : ''}<div>${escHtml(e.text)}</div></div></li>`;
      }).join('');
    }
    function outcomeOf(run) {
      if (run.success) return ['Done', 'good'];
      const [word, tone] = OUTCOME[run.outcome] || ['Ended', ''];
      return [word, tone === 'good' ? 'badc' : tone];
    }
    function uploadsLine(c) {
      const words = { videos: 'videos', dataset: 'LeRobot data', source: 'ride' };
      return SIDES.filter(side => c.sides[side].phase === 'ended').map(side => {
        const u = c.sides[side].uploads;
        const parts = Object.keys(words).map(k => {
          const v = String(u[k] || 'waiting');
          return v === 'done' ? `${words[k]} ✓` : v.startsWith('error') ? `<span class="err">${words[k]} failed: ${escHtml(v.slice(7))}</span>` : `${words[k]} ${escHtml(v)}…`;
        });
        return `Policy ${side} to the Router: ${parts.join(' · ')}`;
      }).join('<br>');
    }
    function statusLine(c, ride, run) {
      if (!c) return 'Start Policy A creates the comparison on the Router and opens a ride for Policy A. Each policy drives on its own ride; in between you drive the rover back by hand, with no ride open.';
      const side = c.phase === 'run_b' ? 'B' : 'A';
      if (c.phase === 'run_a' || c.phase === 'run_b') {
        const label = `<b>Policy ${side}</b> (${escHtml(c.sides[side].label)})`;
        if (!ride || ride.phase === 'starting') return `${label}: ${escHtml((ride && ride.detail) || 'starting')}…`;
        if (ride.phase === 'driving') return `${label} is driving${run ? ` · step ${run.step}/${run.max_steps}` : ''}. Stop (or Space) stops the rover and ends the ride.`;
        return `${label}: ${escHtml(RIDE[ride.phase] || ride.phase)}…`;
      }
      if (c.phase === 'reset') return `<b>Policy A done.</b> No ride is open: drive the rover back to where it started with the d-pad, then start Policy B (${escHtml(c.sides.B.label)}).`;
      if (c.phase === 'compare') return '<b>Both runs done.</b> Score them in step 5.';
      if (c.phase === 'submitted') return '<span class="ok"><b>Submitted.</b> It counts on the Open leaderboard.</span> Start Policy A again for a new comparison.';
      if (c.phase === 'error') return `<span class="err">${escHtml(c.error)}</span>`;
      return '';
    }
    function renderCompare(c) {
      const open = !!c && ['compare', 'submitted'].includes(c.phase);
      $('step5body').hidden = !open;
      if (!open) return;
      if (scoredFor !== c.id) {
        scoredFor = c.id; preference = null; $('abComment').value = '';
        scores = { A: { success: null, partial: null }, B: { success: null, partial: null } };
      }
      const done = c.phase === 'submitted';
      if (done && c.submitted) {
        SIDES.forEach(side => { const o = c.submitted.outcomes[side]; scores[side] = { success: o.success, partial: Math.round(o.partial_success * 100) }; });
        preference = c.submitted.preference;
        if (!$('abComment').value) $('abComment').value = c.submitted.comment || '';
      }
      SIDES.forEach(side => {
        const sc = scores[side], info = c.sides[side];
        $('abLabel' + side).textContent = `Policy ${side} · ${info.label}` + (info.outcome ? ` (model: ${(OUTCOME[info.outcome] || [info.outcome])[0]})` : '');
        document.querySelectorAll(`[data-score-side="${side}"]`).forEach(b => {
          b.setAttribute('aria-checked', String(sc.success !== null && String(sc.success) === b.dataset.success)); b.disabled = done;
        });
        $('abPartialRow' + side).hidden = sc.success === true;
        document.querySelectorAll(`[data-partial-side="${side}"]`).forEach(b => { b.setAttribute('aria-checked', String(Number(b.dataset.partial) === sc.partial)); b.disabled = done; });
        if (document.activeElement !== $('abPartial' + side)) $('abPartial' + side).value = sc.partial === null ? '' : sc.partial;
        $('abPartial' + side).disabled = done;
      });
      document.querySelectorAll('[data-pref]').forEach(b => { b.setAttribute('aria-checked', String(b.dataset.pref === preference)); b.disabled = done; });
      $('abComment').disabled = done;
      const scored = SIDES.every(side => scores[side].success === true || (scores[side].success === false && scores[side].partial !== null));
      const videos = SIDES.every(side => c.sides[side].uploads.videos === 'done');
      $('abSubmit').hidden = done;
      $('abSubmit').disabled = done || !scored || !preference || !videos;
      $('abSubmitStatus').innerHTML = done ? '<span class="ok">Submitted to the Router.</span>'
        : !videos ? 'Waiting for both runs\' videos to reach the Router…' : !scored ? 'Score both runs.' : !preference ? 'Say which run was better.' : '';
    }
    function render(s) {
      if (!s || !s.harness) return;
      const h = s.harness, run = h.run, ride = h.ride, drivers = h.drivers || [], active = !!h.active, c = comparison(s);
      build(drivers);
      if (c && c.phase !== 'submitted') { picked.A = c.sides.A.model; picked.B = c.sides.B.model; }
      SIDES.forEach(side => $('models' + side).querySelectorAll('[data-model]').forEach(b => {
        const on = b.dataset.model === picked[side];
        b.classList.toggle('sel', on); b.setAttribute('aria-checked', String(on)); b.disabled = fixed(s) && !on;
        const line = b.querySelector('.keyline'), [text, tone] = keyLine(drivers.find(x => x.id === b.dataset.model) || {});
        if (line.textContent !== text) line.textContent = text;
        line.className = 'keyline' + (tone ? ' ' + tone : '');
      }));
      const live = s.link_phase === 'connected' && s.link_live;
      const a = driver(s, picked.A), b = driver(s, picked.B);
      const usable = d => !!d && ['ok', 'checking'].includes(keyState(d));
      const done = [!!(live && s.manual), usable(a) && usable(b) && a.id !== b.id, allInstructions().length > 0,
                    !!c && ['compare', 'submitted'].includes(c.phase), !!c && c.phase === 'submitted'];
      const current = done.indexOf(false) < 0 ? 4 : done.indexOf(false);
      STEPS.forEach((id, i) => {
        $(id).classList.toggle('done', done[i]);
        $(id).classList.toggle('current', i === current);
        $(id).querySelector('.tick').textContent = done[i] ? '✓ done' : '';
      });
      instructionBoxes().forEach(t => { t.disabled = fixed(s) || !!s.running; });
      $('abScene').disabled = fixed(s);
      $('maxSteps').disabled = $('maxMinutes').disabled = fixed(s);
      if (c && c.limits && fixed(s)) { $('maxSteps').value = c.limits.steps; $('maxMinutes').value = Math.round(c.limits.minutes); }
      const closing = !!ride && ['ending', 'reconnecting'].includes(ride.phase);
      const phase = c ? c.phase : '';
      $('abStartA').hidden = !!c && phase !== 'submitted';
      $('abStartA').disabled = active || !!s.running;
      $('abStartA').textContent = a ? `Start Policy A · ${a.label}` : 'Start Policy A';
      $('abStartB').hidden = phase !== 'reset';
      $('abStartB').disabled = active;
      $('abStartB').textContent = c ? `Start Policy B · ${c.sides.B.label}` : 'Start Policy B';
      $('abStop').hidden = !active || closing;
      $('abDiscard').hidden = !c || phase === 'submitted' || active;
      $('abRetry').hidden = !c || !SIDES.some(side => Object.values(c.sides[side].uploads).some(v => String(v).startsWith('error')));
      $('abStatus').innerHTML = notice ? `<span class="err">${escHtml(notice)}</span>` : statusLine(c, ride, run);
      $('abUploads').innerHTML = c ? uploadsLine(c) : '';
      renderCompare(c);
      $('aiCard').hidden = !ride;
      if (!ride) return;
      const side = c ? (c.phase === 'run_b' || (c.phase !== 'run_a' && c.sides.B.phase !== 'waiting') ? 'B' : 'A') : '';
      $('aiRide').innerHTML = [ride.ride_id ? `Ride ${escHtml(ride.ride_id)}` : '', ride.run_id ? `run <span class="kbd">${escHtml(ride.run_id)}</span>` : ''].filter(Boolean).join(' · ');
      $('aiLabel').textContent = (side ? `Policy ${side} · ` : '') + `${ride.label} · ${(drivers.find(x => x.id === ride.model) || {}).model || ride.model}`;
      const [word, tone] = !run ? [RIDE[ride.phase] || ride.phase, ride.phase === 'error' ? 'badc' : 'live']
        : run.running ? [STATUS[run.status] || run.status, 'live'] : outcomeOf(run);
      $('aiState').textContent = word;
      $('aiState').className = 'chip' + (tone ? ' ' + tone : '');
      $('aiDetail').textContent = !run ? (ride.error || ride.detail || '') : run.running ? run.detail : run.note;
      const usage = (run && run.usage) || {};
      $('aiFigures').innerHTML = run ? [[`${run.step}/${run.max_steps}`, 'steps'], [`${Math.round(run.elapsed_s)} s`, 'elapsed'],
        [`${(usage.input_tokens || 0).toLocaleString()} / ${(usage.output_tokens || 0).toLocaleString()}`, 'tokens in / out']]
        .map(([v, k]) => `<div><b>${escHtml(v)}</b><small>${k}</small></div>`).join('') : '';
      renderStages(ride, run);
      $('aiStop').hidden = !active || closing;
      if (run && run.picture_seq && run.picture_seq !== pictureSeq) { pictureSeq = run.picture_seq; $('aiPicture').src = '/harness/picture.jpg?seq=' + pictureSeq; }
      $('aiPicture').hidden = !run || !run.picture_seq;
      renderLog(run ? run.log || [] : []);
    }
    return { render };
  })();

  async function poll() {
    try {
      const s = await api('/api/state');
      state = s;
      $('phase').textContent = `${s.robot_type} · ${s.phase}` + (s.mission ? ` · mission ${s.mission}` : '');
      if (!$('bot').value && s.bot) $('bot').value = s.bot;
      if (PAGE_TRACK) $('track').value = PAGE_TRACK;
      else if (s.track && !$('track').dataset.set) { $('track').value = s.session_track || s.track; $('track').dataset.set = '1'; }
      // One operator process drives one rover: a session started on the other track's page is shown here, not run twice.
      const elsewhere = s.running && PAGE_TRACK && s.session_track && s.session_track !== PAGE_TRACK;
      $('trackNotice').hidden = !elsewhere;
      if (elsewhere) $('trackNotice').innerHTML = `A ${escHtml(TRACK_NAMES[s.session_track] || s.session_track)} session is running on this rover. <a href="/${escHtml(s.session_track)}">Go to its page</a> to follow or stop it.`;
      $('start').disabled = s.running; $('abort').disabled = !s.running || elsewhere; $('stop').disabled = !s.running;
      const live = s.link_phase === 'connected' && s.link_live;
      $('liveTag').classList.toggle('on', !!live);
      $('liveBot').textContent = s.bot ? `${s.bot} · ${live ? 'live' : s.link_phase === 'connecting' ? 'connecting' : 'not connected'}` : 'No rover';
      renderEndpoints(s);
      renderInstruction(s);
      const linked = s.link_phase === 'connected' || s.link_phase === 'connecting';
      $('connectBtn').hidden = linked; $('disconnectBtn').hidden = !linked; $('disconnectBtn').disabled = s.running || aiDriving(s) || s.link_phase === 'connecting';
      $('bot').disabled = linked;
      $('status').innerHTML = `Router ${s.router_ok ? '<span class="ok">reachable</span>' : '<span class="err">not reachable at ' + s.api_url + ' (start it: start-router.sh)</span>'} · Rover ${
        s.link_phase === 'connected' ? (s.link_live ? '<span class="ok">connected' + (s.mission ? ' · riding ' + s.mission : ' (preview, no ride)') + '</span>' : '<span class="muted">connected · no stream yet (switching channel; if this stays, Disconnect then Connect)</span>') :
        s.link_phase === 'connecting' ? '<span class="muted">connecting…</span>' :
        s.link_phase === 'error' ? '<span class="err">' + (s.link_error || 'connection failed') + '</span>' : '<span class="muted">not connected</span>'}`;
      if (elsewhere) { renderPrompt(null); $('abCard').hidden = true; }  // its questions are answered on its own page
      else { renderPrompt(s.pending); OpenTrack.render(s); }
      $('log').textContent = s.log.join('\n'); $('log').scrollTop = $('log').scrollHeight;
      $('error').textContent = s.error || '';
      RoverVideo.sync(s.connected ? s.video : null, s.connected);
      $('telemetry').innerHTML = s.telemetry ? Object.entries(s.telemetry).map(([k, v]) => `<span class="chip">${k} ${v}</span>`).join(' ') : (s.link_phase === 'connecting' || s.running ? 'Connecting to the rover…' : 'Not connected. Enter the bot slug and press Connect.');
      renderMap(s.telemetry, s.goal);
      renderDrive(s);
      AiDrivers.render(s);
      renderDiagnostics(s);
      renderResults(s.results);
      $('admin').href = s.api_url + '/admin/overview'; $('review').href = s.api_url + '/api/eval/review/fine-tuning';
    } catch (e) { $('phase').textContent = 'page cannot reach the operator process'; }
    setTimeout(poll, 700);
  }
  RoverMap.init();
  poll();
})();
