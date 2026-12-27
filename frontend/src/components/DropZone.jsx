// File picker as a drop target. A <label> wraps the real (visually hidden) file input,
// so click, Enter and Space still open the native picker and screen readers still
// announce a file input. Once a file is loaded it shrinks to a file row that still
// accepts a drop. The backend validates the file type, as it does for the picker.
import { useEffect, useState } from "react";
import { guardWindowDrop, pickDroppedFile } from "../dropzone.js";
import { useLabels } from "../LabelsContext.jsx";

const ACCEPT = ".csv,.txt,.xlsx,.xls";

export default function DropZone({ onFile, disabled, file }) {
  const t = useLabels();
  const [dragging, setDragging] = useState(false);
  // The Import tab stays mounted, so this guards every tab for the whole session.
  useEffect(() => guardWindowDrop(window), []);

  const over = (e) => {
    e.preventDefault(); // allows the drop
    if (!disabled) setDragging(true);
  };
  const leave = (e) => {
    // dragleave also fires when moving onto a child element; only clear on a real exit.
    if (!e.currentTarget.contains(e.relatedTarget)) setDragging(false);
  };
  const drop = (e) => {
    e.preventDefault();
    setDragging(false);
    if (disabled) return;
    const f = pickDroppedFile(e.dataTransfer);
    if (f) onFile(f);
  };
  const pick = (e) => {
    const f = e.target.files?.[0];
    e.target.value = ""; // so picking the same file again still fires a change
    if (f) onFile(f);
  };

  const cls = ["dropzone", file && "is-compact", dragging && "is-dragging", disabled && "is-disabled"]
    .filter(Boolean).join(" ");

  return (
    <div className="field">
      <span className="field-label" id="file-label">{t("ui.import.file")}</span>
      <label htmlFor="file" className={cls} onDragEnter={over} onDragOver={over} onDragLeave={leave} onDrop={drop}>
        <input id="file" type="file" className="visually-hidden" accept={ACCEPT} disabled={disabled}
               onChange={pick} aria-labelledby="file-label" aria-describedby="file-help" />
        {file ? (
          <>
            <FileIcon />
            <span className="dropzone-file">
              <strong>{file.name}</strong>
              <span className="num-mono">{file.summary}</span>
            </span>
            <span className="dropzone-replace">{dragging ? t("ui.import.drop_release") : t("ui.import.replace")}</span>
          </>
        ) : (
          <>
            <UploadIcon />
            <strong className="dropzone-title">{dragging ? t("ui.import.drop_release") : t("ui.import.drop_title")}</strong>
            <span className="dropzone-formats">{t("ui.import.drop_formats")}</span>
            <span className="btn btn-primary dropzone-browse" aria-hidden="true">{t("ui.import.drop_browse")}</span>
          </>
        )}
      </label>
      <p className="help" id="file-help">{t("ui.import.file_help")}</p>
    </div>
  );
}

function UploadIcon() {
  return (
    <svg className="dropzone-art" viewBox="0 0 152 110" aria-hidden="true" fill="none" strokeLinecap="round" strokeLinejoin="round">
      <ellipse cx="76" cy="96" rx="51" ry="6" fill="#e2e4fa"/>
      <g strokeWidth="1.6" stroke="#9f9ae9">
        <rect x="30" y="19" width="62" height="70" rx="7" transform="rotate(-16 61 54)" fill="#dedcff"/>
        <rect x="64" y="17" width="58" height="70" rx="7" transform="rotate(13 93 52)" fill="#c6efe8" stroke="#69bdb3"/>
        <rect x="44" y="9" width="64" height="80" rx="8" fill="white"/>
        <path d="M55 25h26M55 33h38" strokeWidth="4" stroke="#bdb9f7"/>
        <path d="M55 47h42v28H55zM55 56h42M55 65h42M69 47v28M83 47v28" stroke="#c4c9e8"/>
      </g>
      <circle cx="100" cy="77" r="21" fill="#5844dd" stroke="white" strokeWidth="3"/>
      <path d="M100 86V68m-7 7 7-7 7 7" stroke="white" strokeWidth="3"/>
    </svg>
  );
}

function FileIcon() {
  return (
    <svg className="dropzone-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false" fill="none"
         stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M14 3H7a2 2 0 00-2 2v14a2 2 0 002 2h10a2 2 0 002-2V8z" />
      <path d="M14 3v5h5M9 13h6M9 17h6" />
    </svg>
  );
}
