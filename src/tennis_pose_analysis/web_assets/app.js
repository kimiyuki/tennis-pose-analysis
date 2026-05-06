const state = {
  project: null,
  segments: [],
  filter: 'all',
  selectedSegmentId: null,
};

const labelNames = {
  all: 'all',
  serve_candidate: 'serve',
  stroke_candidate: 'stroke',
  volley_candidate: 'volley',
  unknown: 'unknown',
};

const timelineLanes = ['serve_candidate', 'stroke_candidate', 'volley_candidate'];
const labelPrefixes = {
  serve_candidate: 'serve',
  stroke_candidate: 'stroke',
  volley_candidate: 'volley',
  unknown: 'unknown',
};

const video = document.querySelector('#video');
const projectMeta = document.querySelector('#projectMeta');
const timeline = document.querySelector('#timeline');
const timeAxis = document.querySelector('#timeAxis');
const segmentList = document.querySelector('#segmentList');
const labelFilter = document.querySelector('#labelFilter');
const frameStrip = document.querySelector('#frameStrip');
const rowTemplate = document.querySelector('#segmentRowTemplate');

async function init() {
  const response = await fetch('/api/project');
  state.project = await response.json();
  state.segments = state.project.segments;
  assignSegmentIndexes();
  video.src = state.project.videoUrl;
  projectMeta.textContent = `${state.project.name} / ${state.segments.length} candidate segments`;
  renderFilters();
  renderFrames();
  renderSegments();
  bindEvents();
}

function bindEvents() {
  document.querySelector('#saveButton').addEventListener('click', saveSegments);
  document.querySelector('#addSegmentButton').addEventListener('click', addSegmentAtCurrentTime);
  video.addEventListener('timeupdate', renderPlayhead);
  video.addEventListener('loadedmetadata', () => {
    renderTimeAxis();
    renderTimeline();
  });
  timeline.addEventListener('click', (event) => {
    if (!video.duration) return;
    const rect = timeline.getBoundingClientRect();
    video.currentTime = ((event.clientX - rect.left) / rect.width) * video.duration;
  });
}

function renderFilters() {
  labelFilter.innerHTML = '';
  ['all', 'serve_candidate', 'stroke_candidate', 'volley_candidate', 'unknown'].forEach((label) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = labelNames[label];
    button.classList.toggle('active', state.filter === label);
    button.addEventListener('click', () => {
      state.filter = label;
      renderFilters();
      renderSegments();
    });
    labelFilter.append(button);
  });
}

function renderFrames() {
  frameStrip.innerHTML = '';
  state.project.frames.forEach((frame) => {
    const image = document.createElement('img');
    image.src = frame.url;
    image.alt = frame.name;
    image.title = frame.name;
    image.addEventListener('click', () => {
      const seconds = timestampFromFrameName(frame.name);
      if (seconds !== null) video.currentTime = seconds;
    });
    frameStrip.append(image);
  });
}

function renderSegments() {
  assignSegmentIndexes();
  segmentList.innerHTML = '';
  filteredSegments().forEach((segment) => {
    const row = rowTemplate.content.firstElementChild.cloneNode(true);
    row.dataset.label = segment.label;
    row.dataset.segmentId = segment.id;
    row.classList.toggle('selected', segment.id === state.selectedSegmentId);

    const segmentIndex = row.querySelector('.segment-index');
    const quickLabelButtons = row.querySelectorAll('.quick-labels button');
    const jumpButton = row.querySelector('.jump-button');
    const startInput = row.querySelector('.start-input');
    const endInput = row.querySelector('.end-input');
    const labelInput = row.querySelector('.label-input');
    const noteInput = row.querySelector('.note-input');
    const representativeButton = row.querySelector('.representative-button');
    const deleteButton = row.querySelector('.delete-button');

    segmentIndex.textContent = segmentSelector(segment);
    startInput.value = segment.start.toFixed(1);
    endInput.value = segment.end.toFixed(1);
    labelInput.value = segment.label;
    noteInput.value = segment.note || '';
    representativeButton.classList.toggle('active', Boolean(segment.representative));
    representativeButton.textContent = segment.representative ? '代表 ✓' : '代表';
    quickLabelButtons.forEach((button) => {
      button.classList.toggle('active', button.dataset.label === segment.label);
      button.addEventListener('click', () => {
        segment.label = button.dataset.label;
        segment.source = 'manual';
        assignSegmentIndexes();
        renderTimeline();
        renderSegments();
      });
    });

    jumpButton.addEventListener('click', () => {
      selectSegment(segment.id, { scroll: false });
      video.currentTime = segment.start;
      video.play();
    });
    startInput.addEventListener('change', () => {
      segment.start = Number(startInput.value);
      normalizeSegment(segment);
      renderTimeline();
    });
    endInput.addEventListener('change', () => {
      segment.end = Number(endInput.value);
      normalizeSegment(segment);
      renderTimeline();
    });
    labelInput.addEventListener('change', () => {
      segment.label = labelInput.value;
      segment.source = 'manual';
      renderTimeline();
      renderSegments();
    });
    noteInput.addEventListener('change', () => {
      segment.note = noteInput.value;
      segment.source = 'manual';
    });
    representativeButton.addEventListener('click', () => {
      segment.representative = !segment.representative;
      segment.source = 'manual';
      renderTimeline();
      renderSegments();
    });
    deleteButton.addEventListener('click', () => {
      state.segments = state.segments.filter((candidate) => candidate.id !== segment.id);
      renderTimeline();
      renderSegments();
    });
    segmentList.append(row);
  });
  renderTimeline();
}

function renderTimeline() {
  assignSegmentIndexes();
  const playhead = timeline.querySelector('.timeline-playhead');
  timeline.innerHTML = '';
  timelineLanes.forEach((lane) => {
    const laneElement = document.createElement('div');
    laneElement.className = `timeline-lane lane-${lane}`;
    laneElement.dataset.lane = lane;
    const label = document.createElement('span');
    label.textContent = labelNames[lane];
    laneElement.append(label);
    timeline.append(laneElement);
  });
  const unknownLane = document.createElement('div');
  unknownLane.className = 'timeline-lane lane-unknown';
  unknownLane.dataset.lane = 'unknown';
  timeline.append(unknownLane);
  if (!video.duration) return;

  state.segments.forEach((segment) => {
    const lane = timeline.querySelector(`[data-lane="${laneForSegment(segment)}"]`);
    if (!lane) return;
    const bar = document.createElement('button');
    const startPct = (segment.start / video.duration) * 100;
    const widthPct = Math.max(0.4, ((segment.end - segment.start) / video.duration) * 100);
    bar.type = 'button';
    bar.className = `timeline-segment ${segment.label}${segment.representative ? ' representative' : ''}`;
    bar.dataset.segmentId = segment.id;
    bar.classList.toggle('selected', segment.id === state.selectedSegmentId);
    bar.style.left = `${startPct}%`;
    bar.style.width = `${widthPct}%`;
    bar.textContent = segment.index;
    bar.title = `${segmentSelector(segment)} ${formatTime(segment.start)}-${formatTime(segment.end)} ${segment.note || ''}`;
    bar.addEventListener('click', (event) => {
      event.stopPropagation();
      selectSegment(segment.id);
      video.currentTime = segment.start;
    });
    lane.append(bar);
  });
  if (playhead) timeline.append(playhead);
  renderPlayhead();
}

function renderPlayhead() {
  if (!video.duration) return;
  let playhead = timeline.querySelector('.timeline-playhead');
  if (!playhead) {
    playhead = document.createElement('div');
    playhead.className = 'timeline-playhead';
    timeline.append(playhead);
  }
  playhead.style.left = `${(video.currentTime / video.duration) * 100}%`;
}

function renderTimeAxis() {
  if (!video.duration) return;
  timeAxis.innerHTML = '';
  const marks = 6;
  for (let index = 0; index <= marks; index += 1) {
    const mark = document.createElement('span');
    mark.textContent = formatTime((video.duration / marks) * index);
    timeAxis.append(mark);
  }
}

function filteredSegments() {
  if (state.filter === 'all') return state.segments;
  return state.segments.filter((segment) => segment.label === state.filter);
}

function addSegmentAtCurrentTime() {
  const start = Math.max(0, video.currentTime - 2.5);
  const end = Math.min(video.duration || start + 5, start + 5);
  state.segments.push({
    id: `manual-${Date.now()}`,
    start,
    end,
    label: 'unknown',
    confidence: 1,
    note: '',
    source: 'manual',
    representative: false,
  });
  state.segments.sort((a, b) => a.start - b.start);
  assignSegmentIndexes();
  renderTimeline();
  renderSegments();
}

async function saveSegments() {
  state.segments.forEach(normalizeSegment);
  const response = await fetch('/api/segments', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ segments: state.segments }),
  });
  const payload = await response.json();
  state.segments = payload.segments;
  assignSegmentIndexes();
  renderTimeline();
  renderSegments();
  showToast('segments.csv / labels.json を保存しました');
}

function normalizeSegment(segment) {
  segment.start = Math.max(0, Number(segment.start));
  segment.end = Math.max(segment.start + 0.1, Number(segment.end));
  segment.source = segment.source || 'manual';
  segment.representative = Boolean(segment.representative);
}

function showToast(message) {
  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.textContent = message;
  document.body.append(toast);
  setTimeout(() => toast.remove(), 1800);
}

function formatTime(seconds) {
  const safeSeconds = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(safeSeconds / 60);
  const rest = safeSeconds % 60;
  return `${minutes}:${String(rest).padStart(2, '0')}`;
}

function timestampFromFrameName(name) {
  const match = name.match(/_(\d+)ms\.jpg$/);
  if (!match) return null;
  return Number(match[1]) / 1000;
}

function laneForSegment(segment) {
  if (timelineLanes.includes(segment.label)) return segment.label;
  return 'unknown';
}

function segmentSelector(segment) {
  return `${labelPrefixes[segment.label] || 'unknown'}:${segment.index || '?'}`;
}

function assignSegmentIndexes() {
  const counters = { serve_candidate: 0, stroke_candidate: 0, volley_candidate: 0, unknown: 0 };
  state.segments
    .sort((a, b) => a.start - b.start || a.end - b.end)
    .forEach((segment) => {
      const label = timelineLanes.includes(segment.label) ? segment.label : 'unknown';
      counters[label] += 1;
      segment.index = counters[label];
      segment.selector = segmentSelector(segment);
    });
}

function selectSegment(segmentId, options = { scroll: true }) {
  state.selectedSegmentId = segmentId;
  renderTimeline();
  document.querySelectorAll('.segment-row').forEach((row) => {
    row.classList.toggle('selected', row.dataset.segmentId === segmentId);
  });
  if (options.scroll) {
    document.querySelector(`.segment-row[data-segment-id="${segmentId}"]`)?.scrollIntoView({
      behavior: 'smooth',
      block: 'nearest',
    });
  }
}

init().catch((error) => {
  console.error(error);
  projectMeta.textContent = `failed: ${error.message}`;
});
