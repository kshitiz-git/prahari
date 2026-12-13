import { useRef, useState } from 'react'
import { deleteSubject, enrollSubject } from '../api'
import type { WatchlistSubject } from '../types'

interface Props {
  subjects: WatchlistSubject[]
  onChanged: () => void
}

const EMPTY_FORM = { subject_id: '', name: '', threat_level: 'low', known_associates: '' }

/**
 * Enrollment (TDR.md § 6) — what "training" means here. It extracts an
 * embedding from the uploaded photos and writes it to the gallery. No model is
 * trained here, so a subject with no photo can never be matched.
 */
export function WatchlistPanel({ subjects, onChanged }: Props) {
  const [form, setForm] = useState(EMPTY_FORM)
  const [busy, setBusy] = useState(false)
  const [log, setLog] = useState<string[]>([])
  const faceRef = useRef<HTMLInputElement | null>(null)
  const bodyRef = useRef<HTMLInputElement | null>(null)

  const say = (line: string) => setLog((prev) => [line, ...prev].slice(0, 8))

  const submit = async (event: React.FormEvent) => {
    event.preventDefault()
    setBusy(true)
    try {
      const data = new FormData()
      data.append('subject_id', form.subject_id.trim())
      data.append('name', form.name.trim())
      data.append('threat_level', form.threat_level)
      data.append('known_associates', form.known_associates)
      Array.from(faceRef.current?.files ?? []).forEach((file) => data.append('face_images', file))
      const bodyFile = bodyRef.current?.files?.[0]
      if (bodyFile) data.append('body_image', bodyFile)

      const result = await enrollSubject(data)
      say(
        `Enrolled ${result.subject_id} — face vector: ${result.has_face_vec ? 'yes' : 'NO'}, ` +
          `body vector: ${result.has_body_vec ? 'yes' : 'no'}`,
      )
      result.warnings.forEach((warning) => say(`! ${warning}`))
      if (!result.has_face_vec) {
        say('! Without a face vector this subject can never be matched by the pipeline.')
      }
      setForm(EMPTY_FORM)
      if (faceRef.current) faceRef.current.value = ''
      if (bodyRef.current) bodyRef.current.value = ''
      onChanged()
    } catch (error) {
      say(`Enroll failed: ${(error as Error).message}`)
    } finally {
      setBusy(false)
    }
  }

  const remove = async (subjectId: string) => {
    try {
      await deleteSubject(subjectId)
      say(`Removed ${subjectId}`)
      onChanged()
    } catch (error) {
      say(`Delete failed: ${(error as Error).message}`)
    }
  }

  return (
    <section className="panel panel-watchlist">
      <div className="panel-head">
        <h2>Watchlist &amp; Enrollment</h2>
        <span className="panel-note">{subjects.length} enrolled</span>
      </div>

      <div className="scroll watchlist-scroll">
        <table className="table">
          <thead>
            <tr>
              <th>Subject</th>
              <th>Threat</th>
              <th>Vectors</th>
              <th>Associates</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {subjects.length === 0 && (
              <tr>
                <td colSpan={5} className="empty">
                  Gallery is empty — enroll a subject below.
                </td>
              </tr>
            )}
            {subjects.map((subject) => (
              <tr key={subject.subject_id}>
                <td>
                  <div>{subject.name}</div>
                  <div className="mono muted">{subject.subject_id}</div>
                </td>
                <td>
                  <span className={`tag tag-${subject.threat_level}`}>{subject.threat_level}</span>
                </td>
                <td
                  className="mono"
                  title="A subject with no face vector can never be matched by the pipeline"
                >
                  <span className={subject.has_face_vec ? 'ok' : 'muted'}>
                    face {subject.has_face_vec ? '✓' : '✗'}
                  </span>{' '}
                  <span className={subject.has_body_vec ? 'ok' : 'muted'}>
                    body {subject.has_body_vec ? '✓' : '✗'}
                  </span>
                </td>
                <td className="muted">{subject.known_associates.join(', ') || '—'}</td>
                <td>
                  <button
                    type="button"
                    className="btn-ghost"
                    onClick={() => remove(subject.subject_id)}
                    title={`Remove ${subject.subject_id} from the gallery`}
                  >
                    remove
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <form className="enroll-form" onSubmit={submit}>
        <div className="field-row">
          <label>
            Subject ID
            <input
              required
              value={form.subject_id}
              onChange={(e) => setForm({ ...form, subject_id: e.target.value })}
              placeholder="Subject_47"
            />
          </label>
          <label>
            Name
            <input
              required
              value={form.name}
              onChange={(e) => setForm({ ...form, name: e.target.value })}
              placeholder="Subject 47"
            />
          </label>
        </div>
        <div className="field-row">
          <label>
            Threat level
            <select
              value={form.threat_level}
              onChange={(e) => setForm({ ...form, threat_level: e.target.value })}
            >
              <option value="low">low</option>
              <option value="medium">medium</option>
              <option value="high">high</option>
            </select>
          </label>
          <label>
            Known associates
            <input
              value={form.known_associates}
              onChange={(e) => setForm({ ...form, known_associates: e.target.value })}
              placeholder="Subject_12, Subject_99"
            />
          </label>
        </div>
        <div className="field-row">
          <label>
            Face photos (1–5)
            <input ref={faceRef} type="file" accept="image/*" multiple />
          </label>
          <label>
            Body shot (optional)
            <input ref={bodyRef} type="file" accept="image/*" />
          </label>
        </div>
        <button type="submit" disabled={busy}>
          {busy ? 'Enrolling…' : 'Enroll subject'}
        </button>
      </form>

      {log.length > 0 && (
        <div className="enroll-log">
          {log.map((line, index) => (
            <div key={index} className={line.startsWith('!') ? 'warn' : ''}>
              {line}
            </div>
          ))}
        </div>
      )}
    </section>
  )
}
