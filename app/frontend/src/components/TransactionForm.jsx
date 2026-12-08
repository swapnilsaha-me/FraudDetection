import { useState } from "react";

// Preserve the original component name, replacing manual synthetic entry with
// file upload / selection. A single selected row is scored elsewhere in App.
export default function TransactionForm({ files, localFiles, fileId, busy,
  onSelectFile, onUpload, onRegisterLocal }) {
  const [localName, setLocalName] = useState("");
  const [upload, setUpload] = useState(null);
  return (
    <div className="dataset-controls">
      <label>Imported CSV files
        <select value={fileId} onChange={(e) => onSelectFile(e.target.value)}>
          <option value="">-- Choose an imported CSV --</option>
          {files.map((f) => <option key={f.id} value={f.id}>{f.name} ({f.row_count.toLocaleString()} rows)</option>)}
        </select>
      </label>
      <div className="csv-upload">
        <label>Upload a new CSV
          <input type="file" accept=".csv,text/csv" onChange={(e) => setUpload(e.target.files?.[0] || null)} />
        </label>
        <button type="button" disabled={busy || !upload} onClick={async () => {
          await onUpload(upload);
          setUpload(null);
        }}>Upload CSV</button>
      </div>
      <div className="csv-upload">
        <label>Or use existing evaluation CSV
          <select value={localName} onChange={(e) => setLocalName(e.target.value)}>
            <option value="">-- From configured CSV directory --</option>
            {localFiles.map((f) => <option key={f.name} value={f.name}>{f.name}</option>)}
          </select>
        </label>
        <button type="button" disabled={busy || !localName} onClick={() => onRegisterLocal(localName)}>
          Import local CSV
        </button>
      </div>
    </div>
  );
}
