// Throughput + latency benchmark for the three face endpoints.
//
// Each VU loops over the three endpoints so the mix stays realistic; a separate
// scenario set isolates detect-only to expose detection cost on its own.
//
//   k6 run -e STAGE=smoke   bench.js    # 1 VU  / 20s  sanity
//   k6 run -e STAGE=load    bench.js    # ramps to MAX_VUS
//   k6 run -e STAGE=stress  bench.js    # past saturation, watch for 503/timeouts
//   k6 run -e STAGE=soak    bench.js    # steady state, late degradation
import http from 'k6/http';
import { check } from 'k6';
import { Trend, Rate, Counter } from 'k6/metrics';
import encoding from 'k6/encoding';

const BASE = __ENV.BASE || 'http://127.0.0.1:9341';
const STAGE = __ENV.STAGE || 'load';
const MAX_VUS = Number(__ENV.MAX_VUS || 16);
// ONLY=detect|embeddings|compare pins every iteration to one endpoint, so a single
// stage measures that endpoint's own capacity instead of the 3-way mix.
const ONLY = (__ENV.ONLY || '').toLowerCase();
const STAGES = {
  smoke: [{ duration: '20s', target: 1 }],  // unused for smoke; kept for MSG
  load: [
    { duration: '30s', target: Math.max(2, Math.floor(MAX_VUS / 2)) },
    { duration: '60s', target: MAX_VUS },
    { duration: '15s', target: 0 },
  ],
  stress: [
    { duration: '20s', target: MAX_VUS },
    { duration: '40s', target: MAX_VUS * 2 },
    { duration: '40s', target: MAX_VUS * 4 },
    { duration: '15s', target: 0 },
  ],
  // cap: short ramp to a fixed VU count, then hold. Used by the sweep to compare
  // configurations by sustained throughput rather than by peak latency.
  cap: [
    { duration: '15s', target: Number(__ENV.MAX_VUS || 8) },
    { duration: '45s', target: Number(__ENV.MAX_VUS || 8) },
    { duration: '5s', target: 0 },
  ],
  soak: [
    { duration: '30s', target: MAX_VUS },
    { duration: __ENV.SOAK_MIN || '5m', target: MAX_VUS },
    { duration: '15s', target: 0 },
  ],
};

// Per-endpoint trends so the report can separate detect from recognize cost.
const detectTrend = new Trend('detect_ms', true);
const embedTrend = new Trend('embed_ms', true);
const compareTrend = new Trend('compare_ms', true);
const detectFaces = new Trend('detect_faces');
const similarity = new Trend('compare_similarity', false);
const livenessPresent = new Rate('liveness_field_present');
const simMismatch = new Counter('compare_similarity_mismatch');
// The reference score is captured on the first compare and reused, so the check
// tests model determinism instead of another machine's exact float (lib versions
// shift the last digits: 0.664046 locally vs 0.663907 on this host).
let referenceSimilarity = null;

export const options = {
  scenarios: {
    // Smoke starts with VUs already running: a ramp from zero would end the test
    // before the single VU got through one iteration.
    // STAGE=rate holds a fixed arrival rate so configurations are comparable:
    // a ramping VU test measures saturation, not capacity at a known load.
    faces: STAGE === 'smoke'
      ? {
        executor: 'constant-vus',
        vus: 1,
        duration: __ENV.SMOKE_DURATION || '20s',
        gracefulStop: '10s',
      }
      : STAGE === 'rate'
      ? {
        executor: 'constant-arrival-rate',
        rate: Number(__ENV.RATE || 8),
        timeUnit: '1s',
        duration: __ENV.DURATION || '30s',
        preAllocatedVUs: Number(__ENV.PRE_VUS || 4),
        maxVUs: Number(__ENV.MAX_VUS || 32),
        gracefulStop: '15s',
      }
      : {
        executor: 'ramping-vus',
        startVUs: 0,
        stages: STAGES[STAGE] || STAGES.load,
        gracefulRampDown: '10s',
      },
  },
  thresholds: {
    http_req_failed: ['rate<0.01'],
    'http_req_duration{endpoint:detect}': ['p(95)<2000'],
    checks: ['rate>0.99'],
  },
  summaryTrendStats: ['count', 'avg', 'min', 'med', 'p(90)', 'p(95)', 'p(99)', 'max'],
};

const A = open('../samples/Rob_Lowe_0001.jpg', 'b');
const B = open('../samples/Rob_Lowe_0002.jpg', 'b');

function face(file, name) {
  return http.file(file, name, 'image/jpeg');
}

function timed(res, trend, tag) {
  trend.add(res.timings.duration);
  return res;
}

export default function () {
  const pick = ONLY === 'detect' ? 0 : ONLY === 'embeddings' ? 1 : ONLY === 'compare' ? 2 : __ITER % 3;

  if (pick === 0) {
    const res = timed(
      http.post(`${BASE}/v1/detect`, { image: face(A, 'a.jpg'), max_faces: '5' },
        { tags: { endpoint: 'detect' } }),
      detectTrend,
    );
    check(res, {
      'detect 200': (r) => r.status === 200,
      'detect has faces': (r) => {
        try {
          const b = JSON.parse(r.body);
          detectFaces.add(b.faces.length);
          // Liveness must be absent when the deployment has it disabled.
          if (b.faces.length) livenessPresent.add(b.faces[0].liveness === undefined);
          return b.faces.length >= 1;
        } catch (e) {
          return false;
        }
      },
    });
  } else if (pick === 1) {
    const res = timed(
      http.post(`${BASE}/v1/embeddings`, { image: face(A, 'a.jpg') },
        { tags: { endpoint: 'embeddings' } }),
      embedTrend,
    );
    check(res, {
      'embeddings 200': (r) => r.status === 200,
      'embedding is 512-dim': (r) => {
        try {
          return JSON.parse(r.body).faces[0].embedding.length === 512;
        } catch (e) {
          return false;
        }
      },
    });
  } else {
    const res = timed(
      http.post(`${BASE}/v1/compare`,
        { source: face(A, 'a.jpg'), target: face(B, 'b.jpg') },
        { tags: { endpoint: 'compare' } }),
      compareTrend,
    );
    check(res, {
      'compare 200': (r) => r.status === 200,
      'compare matched': (r) => {
        try {
          const b = JSON.parse(r.body);
          similarity.add(b.similarity);
          // Deterministic model: the same pair must always score the same.
          if (referenceSimilarity === null) referenceSimilarity = b.similarity;
          if (Math.abs(b.similarity - referenceSimilarity) > 1e-6) simMismatch.add(1);
          return b.matched === true;
        } catch (e) {
          return false;
        }
      },
    });
  }
}

export function handleSummary(data) {
  const out = { stdout: textSummary(data) };
  // JSON export is opt-in: k6 cannot create directories, so writing it by default
  // aborts the whole summary with "no such file or directory" whenever bench/results
  // is missing (any direct `k6 run bench.js` from a fresh checkout). Scripts that
  // need the JSON pass -e EXPORT=1 after creating the directory.
  if (__ENV.EXPORT === '1') {
    out[`bench/results/k6-${STAGE}.json`] = JSON.stringify(data, null, 2);
  }
  return out;
}

function textSummary(data) {
  const m = data.metrics;
  const line = (name, key) => {
    const v = m[key];
    if (!v) return `${name.padEnd(22)} <none>\n`;
    const t = v.values;
    return `${name.padEnd(22)} n=${String(t.count ?? '-').padEnd(7)} ` +
      `avg=${fmt(t.avg)} p50=${fmt(t.med)} p95=${fmt(t['p(95)'])} p99=${fmt(t['p(99)'])} max=${fmt(t.max)}\n`;
  };
  const fmt = (v) => (v === undefined ? '-' : `${Number(v).toFixed(1)}ms`);
  const rps = m.http_reqs ? (m.http_reqs.values.rate ?? 0).toFixed(2) : '0';
  const failed = m.http_req_failed ? (m.http_req_failed.values.rate * 100).toFixed(2) : '0';
  const checks = m.checks ? (m.checks.values.rate * 100).toFixed(2) : '0';
  return [
    `\n=== stage ${STAGE}${ONLY ? ' [' + ONLY + ' only]' : ' [mixed]'} | vus max ${MAX_VUS} ===`,
    `throughput             ${rps} req/s`,
    `failed                 ${failed} %`,
    `checks passed          ${checks} %`,
    `total requests         ${m.http_reqs ? m.http_reqs.values.count : 0}`,
    line('detect', 'detect_ms'),
    line('embeddings', 'embed_ms'),
    line('compare', 'compare_ms'),
    line('http (all)', 'http_req_duration'),
    `faces per detect       avg ${(m.detect_faces?.values.avg ?? 0).toFixed(2)}`,
    `compare similarity     avg ${(m.compare_similarity?.values.avg ?? 0).toFixed(6)}`,
    `liveness absent        ${(100 * (m.liveness_field_present?.values.rate ?? 0)).toFixed(1)} %`,
    `similarity mismatches  ${m.compare_similarity_mismatch?.values.count ?? 0}`,
    '',
  ].join('\n');
}
