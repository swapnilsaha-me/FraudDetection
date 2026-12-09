// Same API module name and /api proxy as the existing React/Vite repository.
async function request(path, options = {}) {
  const res = await fetch(path, options);
  let data;
  try { data = await res.json(); } catch { data = {}; }
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

const jsonPost = (url, data) => request(url, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(data),
});

export const api = {
  meta: () => request("/api/meta"),
  model: () => request("/api/model"),
  files: () => request("/api/files"),
  localFiles: () => request("/api/files/local"),
  upload: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/api/files/upload", { method: "POST", body: form });
  },
  registerLocal: (filename) => jsonPost("/api/files/register", { filename }),
  transactions: (id, { page = 1, pageSize = 25, search = "" } = {}) => {
    const qs = new URLSearchParams({ page, page_size: pageSize, search });
    return request(`/api/files/${encodeURIComponent(id)}/transactions?${qs}`);
  },
  transaction: (fileId, rowNumber) =>
    request(`/api/files/${encodeURIComponent(fileId)}/transactions/${rowNumber}`),
  person: (personId) => request(`/api/persons/${encodeURIComponent(personId)}`),
  predict: (fileId, rowNumber, context = {}) =>
    jsonPost("/api/predict", { file_id: fileId, row_number: rowNumber, context }),
};
