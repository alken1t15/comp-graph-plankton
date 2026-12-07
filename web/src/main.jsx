import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Glass } from 'glisse';
import { ArrowDown, ArrowRight, BarChart3, ChevronDown, FlaskConical, ImagePlus, Microscope, Search, Upload, X } from 'lucide-react';
import '@fontsource-variable/manrope';
import 'glisse/styles.css';
import './style.css';
import russianClasses from './classes-ru.json';

const decimal = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 });
const integer = new Intl.NumberFormat('ru-RU');
const percent = (probability) => probability > 0 && probability < 0.0001
  ? '< 0,01 %'
  : decimal.format(probability * 100) + ' %';
const className = (name) => russianClasses[name] ?? name.replaceAll('_', ' ');

function Predictions({ rows, phase }) {
  const [query, setQuery] = useState('');
  const normalize = (text) => text.trim().toLowerCase().replaceAll('_', ' ').replaceAll('ё', 'е');
  const search = normalize(query);
  const filtered = rows.filter(([name]) => normalize(className(name)).includes(search) || normalize(name).includes(search));

  if (!rows.length) {
    return (
      <div className="empty">
        <span className={'empty-icon' + (phase === 'busy' ? ' is-busy' : '')}><BarChart3 size={28} aria-hidden="true" /></span>
        <strong>{phase === 'busy' ? 'Анализируем снимок' : 'Здесь появится прогноз'}</strong>
        <p>{phase === 'busy' ? 'Модель оценивает вероятности классов.' : 'Добавьте изображение, чтобы увидеть наиболее вероятные классы.'}</p>
      </div>
    );
  }
  return (
    <>
      <ol className="predictions" aria-label="Пять наиболее вероятных классов">
        {rows.slice(0, 5).map(([name, probability], index) => (
          <li key={name}>
            <div className="prediction-label">
              <span title={name}>{className(name)}</span>
              <strong>{percent(probability)}</strong>
            </div>
            <div className="track" aria-hidden="true">
              <span className={index === 0 ? 'leading' : ''} style={{ width: `${probability * 100}%` }} />
            </div>
          </li>
        ))}
      </ol>
      <details className="distribution">
        <summary>Все вероятности <span>{rows.length}</span><ChevronDown size={16} aria-hidden="true" /></summary>
        <label className="search">
          <Search size={16} aria-hidden="true" />
              <input type="search" placeholder="Например, протист" aria-label="Поиск по названию класса" value={query} onChange={(event) => setQuery(event.target.value)} />
        </label>
        {filtered.length ? (
          <div className="table-scroll" tabIndex={0} role="region" aria-label="Таблица вероятностей">
            <table><thead><tr><th scope="col">Класс</th><th scope="col">Вероятность</th></tr></thead>
              <tbody>{filtered.map(([name, probability]) => <tr key={name}><td title={name}>{className(name)}</td><td>{percent(probability)}</td></tr>)}</tbody>
            </table>
          </div>
        ) : <p className="no-match">По этому запросу классов нет.</p>}
      </details>
    </>
  );
}

function Quality({ model }) {
  const quality = model?.quality;
  return (
    <section className="quality section" id="quality" aria-labelledby="quality-title">
      <div className="section-heading">
        <h2 id="quality-title">Качество модели</h2>
        <p>{quality ? `${model.model} · ${integer.format(quality.images)} снимков ${quality.split === 'holdout' ? 'отложенной выборки' : 'валидации'}` : model?.model}</p>
      </div>
      <Glass variant="regular" className="quality-card">
        <div className="metric"><span>Классы</span><strong>{model ? integer.format(model.classes) : '—'}</strong><small>Категории в прогнозе</small></div>
        <div className="metric"><span>Точность</span><strong>{quality ? percent(quality.accuracy) : '—'}</strong><small>Доля правильных первых прогнозов</small></div>
        <div className="metric"><span>Log loss</span><strong>{quality ? new Intl.NumberFormat('ru-RU', { minimumFractionDigits: 4, maximumFractionDigits: 4 }).format(quality.log_loss) : '—'}</strong><small>Ошибка вероятностей, ниже — лучше</small></div>
      </Glass>
      {!quality && <p className="quality-note">{model ? 'Для загруженной версии модели нет привязанного отчёта об оценке.' : 'Сведения о модели временно недоступны.'}</p>}
      <p className="quality-note">Модель обучена на снимках отдельных объектов. Загружайте изображение с одним объектом в кадре.</p>
    </section>
  );
}

function App() {
  const [model, setModel] = useState(null);
  const [image, setImage] = useState(null);
  const [rows, setRows] = useState([]);
  const [phase, setPhase] = useState('idle');
  const [error, setError] = useState('');
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef(null);
  const active = useRef(null);
  const previewUrl = useRef(null);
  const pickerButton = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch('/model', { signal: controller.signal }).then((response) => {
      if (!response.ok) throw new Error();
      return response.json();
    }).then(setModel).catch(() => {});
    return () => {
      controller.abort();
      active.current?.abort();
      if (previewUrl.current) URL.revokeObjectURL(previewUrl.current);
    };
  }, []);

  function clearPreview() {
    if (previewUrl.current) URL.revokeObjectURL(previewUrl.current);
    previewUrl.current = null;
    setImage(null);
  }

  function clear() {
    active.current?.abort();
    active.current = null;
    clearPreview();
    setRows([]);
    setError('');
    setPhase('idle');
    fileInput.current.value = '';
    requestAnimationFrame(() => pickerButton.current?.focus());
  }

  async function analyze(getFile, scroll = false) {
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    setError('');
    setRows([]);
    clearPreview();
    setPhase('busy');
    if (scroll) document.querySelector('#analysis')?.scrollIntoView();
    try {
      const file = await getFile(controller.signal);
      if (controller.signal.aborted) return;
      if (!file.size || file.size > 10 * 1024 * 1024) throw new Error('Выберите непустой снимок размером до 10 МБ.');
      if (!['image/jpeg', 'image/png'].includes(file.type) && !(!file.type && /\.(jpe?g|png)$/i.test(file.name))) {
        throw new Error('Поддерживаются JPEG и PNG. Выберите снимок в одном из этих форматов.');
      }
      previewUrl.current = URL.createObjectURL(file);
      setImage({ url: previewUrl.current, name: file.name, size: file.size });
      const response = await fetch('/predict', {
        method: 'POST', body: file, signal: controller.signal,
        headers: { 'Content-Type': 'application/octet-stream' },
      });
      const body = await response.json();
      if (controller.signal.aborted) return;
      if (!response.ok) throw new Error(body.error || 'Не удалось получить прогноз.');
      const sorted = Object.entries(body).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
      setRows(sorted);
      setPhase('ready');
    } catch (failure) {
      if (controller.signal.aborted) return;
      if (failure instanceof TypeError || failure instanceof SyntaxError) {
        setError('Не удалось связаться с локальной моделью. Проверьте запуск сервера и повторите попытку.');
      } else {
        setError(failure.message);
      }
      clearPreview();
      setPhase('error');
    }
  }

  function example() {
    analyze(async (signal) => {
      const response = await fetch('/example', { signal });
      if (!response.ok) throw new Error('Пример недоступен. Выберите свой снимок.');
      return new File([await response.blob()], 'Пример Kaggle.jpg', { type: 'image/jpeg' });
    }, true);
  }

  function drop(event) {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files[0];
    if (file) analyze(() => file);
  }

  return (
    <>
      <a className="skip" href="#analysis">К анализу снимка</a>
      <header className="shell header">
        <a className="brand" href="#" aria-label="Планктон, начало страницы"><span><Microscope size={22} aria-hidden="true" /></span>Планктон</a>
        <Glass variant="regular" className="nav-glass">
          <nav aria-label="Разделы"><a href="#analysis">Анализ снимка</a><a href="#quality">Качество модели</a></nav>
        </Glass>
      </header>
      <main className="shell">
        <section className="hero" aria-labelledby="page-title">
          <img className="hero-photo" src="/jellyfish.jpg" alt="" data-glisse-backdrop fetchPriority="high" />
          <div className="hero-shade" />
          <div className="hero-content">
            <h1 id="page-title">Классификация<br /><span>планктона</span></h1>
            <p>Загрузите снимок планктона, чтобы увидеть, к каким классам его относит модель.</p>
            <div className="hero-actions">
              <button className="primary" onClick={() => fileInput.current.click()}><Upload size={19} aria-hidden="true" />Загрузить снимок</button>
              {model?.example && <Glass variant="clear" className="example-glass"><button className="secondary" onClick={example}>Попробовать пример<ArrowRight size={17} aria-hidden="true" /></button></Glass>}
            </div>
          </div>
          <a className="hero-down" href="#analysis" aria-label="Перейти к анализу снимка"><ArrowDown size={19} aria-hidden="true" /></a>
        </section>

        <section className="section" id="analysis" aria-labelledby="analysis-title">
          <div className="section-heading">
            <h2 id="analysis-title">Анализ снимка</h2>
            <p>Изображение обрабатывается на этом компьютере.</p>
          </div>
          <div className="workbench">
            <Glass variant="regular" className="panel">
              <h3><ImagePlus size={19} aria-hidden="true" />Изображение</h3>
              <input ref={fileInput} type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png" hidden
                onChange={(event) => {
                  const file = event.target.files[0];
                  event.target.value = '';
                  if (file) analyze(() => file, true);
                }} />
              <div className={'drop-zone' + (dragging ? ' dragging' : '') + (image ? ' has-image' : '')}
                onDragOver={(event) => {
                  if (!event.dataTransfer.types.includes('Files')) return;
                  event.preventDefault();
                  setDragging(true);
                }} onDragLeave={(event) => {
                  if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false);
                }} onDrop={drop}>
                {image ? (
                  <img className="preview" src={image.url} alt="Загруженное изображение для анализа" />
                ) : (
                  <button type="button" className="drop-button" ref={pickerButton} onClick={() => fileInput.current.click()}>
                    <span className="upload-icon"><Upload size={24} aria-hidden="true" /></span>
                    <strong>Выберите снимок</strong>
                    <span>или перетащите его сюда</span>
                    <small>JPEG или PNG · до 10 МБ</small>
                  </button>
                )}
              </div>
              {image && (
                <div className="file-line">
                  <div className="file-text"><strong title={image.name}>{image.name}</strong><small>{decimal.format(image.size / 1024)} КБ</small></div>
                  <button className="quiet" onClick={() => fileInput.current.click()}>Заменить</button>
                  <button className="icon-button" aria-label="Удалить снимок" onClick={clear}><X size={18} aria-hidden="true" /></button>
                </div>
              )}
              {error && <p className="error" role="alert">{error}</p>}
            </Glass>
            <Glass variant="regular" className="panel results" aria-busy={phase === 'busy'}>
              <h3><BarChart3 size={19} aria-hidden="true" />Результат</h3>
              <Predictions key={rows[0]?.[0] ?? phase} rows={rows} phase={phase} />
            </Glass>
          </div>
          <p className="sr-only" role="status">{phase === 'busy' ? 'Снимок анализируется.' : phase === 'ready' ? `Прогноз готов. Первый класс: ${className(rows[0][0])}, ${percent(rows[0][1])}.` : ''}</p>
        </section>

        <Quality model={model} />
      </main>
      <footer className="shell footer">
        <span><FlaskConical size={16} aria-hidden="true" /> Учебный проект по компьютерному зрению</span>
        <a href="https://unsplash.com/photos/yVGwzfptFpo" rel="noreferrer">Фото · James Lee</a>
      </footer>
    </>
  );
}

createRoot(document.getElementById('root')).render(<App />);
