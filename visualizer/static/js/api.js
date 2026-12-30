/**
 * api.js — REST client for the Planck Workbench Python stdlib server.
 */

async function jsonReq(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

export const api = {
  listWorkspace(path = null) {
    const q = path ? `?path=${encodeURIComponent(path)}` : '';
    return jsonReq(`/api/workspace${q}`);
  },
  listRuns() {
    return jsonReq('/api/runs');
  },
  getRun(runId) {
    return jsonReq(`/api/runs/${encodeURIComponent(runId)}`);
  },
  openPath(path) {
    return jsonReq('/api/runs/open', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    });
  },
  async uploadFileList(fileList) {
    const files = [];
    for (const f of fileList) {
      const buf = await f.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let bin = '';
      for (let i = 0; i < bytes.length; i += 0x8000) {
        bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      }
      files.push({ name: f.name, encoding: 'base64', content: btoa(bin) });
    }
    return jsonReq('/api/runs/upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ files }),
    });
  },
  reloadRun(runId) {
    return jsonReq(`/api/runs/${encodeURIComponent(runId)}/reload`, { method: 'POST' });
  },
  deleteRun(runId) {
    return jsonReq(`/api/runs/${encodeURIComponent(runId)}`, { method: 'DELETE' });
  },
  async getLog(runId) {
    const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/log`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.text();
  },
  async fetchSurface(runId, params) {
    const qs = new URLSearchParams(params).toString();
    const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/surface?${qs}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${res.status}`);
    }
    const meta = JSON.parse(res.headers.get('X-Grid-Meta') || '{}');
    const buf = await res.arrayBuffer();
    return { meta, grid: new Float32Array(buf) };
  },
  generateHfinp(spec) {
    return jsonReq('/api/hfinp/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(spec),
    });
  },
  startJob(payload) {
    return jsonReq('/api/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },
  stopJob(jobId) {
    return jsonReq(`/api/jobs/${encodeURIComponent(jobId)}/stop`, { method: 'POST' });
  },
};
