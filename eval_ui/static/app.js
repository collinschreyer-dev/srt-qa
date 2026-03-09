/**
 * Pipeline Evaluation Framework – Frontend Application
 *
 * Vanilla JavaScript application that drives the Eval_UI:
 *   • File upload via drag-and-drop or file picker
 *   • Pipeline run management (start, stream, download)
 *   • Real-time SSE streaming of stage events
 *   • DOM rendering of stage cards, JSON results, LLM interactions
 *   • Document viewer with full-text display and view toggle
 *   • Summary table on run completion
 *   • Friendly, guided walkthrough of each pipeline stage
 */

(function () {
  'use strict';

  // ─── State ───────────────────────────────────────────────────────────
  let currentSolicitationId = null;
  let currentRunId = null;
  let selectedFiles = [];
  let eventSource = null;
  let runInProgress = false;

  const documentTexts = {};
  const pipelineResults = {};

  // ─── Stage Descriptions ──────────────────────────────────────────────
  // Plain-English explanations of what each pipeline stage does and why.
  const stageDescriptions = {
    document_loading: {
      title: 'Document Loading',
      icon: '📄',
      what: 'The system reads your uploaded document and extracts all the text from it.',
      why: 'Before we can analyze anything, we need to pull the readable content out of the PDF so the AI can work with it.',
    },
    applicability_analysis: {
      title: '508 Applicability Check',
      icon: '🔍',
      what: 'The AI reads through the document to determine whether Section 508 accessibility requirements apply to this solicitation.',
      why: 'Not every government document requires 508 compliance. This step figures out if the solicitation involves information and communication technology (ICT) that would trigger accessibility requirements.',
    },
    ict_analysis: {
      title: 'ICT Type Detection',
      icon: '💻',
      what: 'The AI identifies what types of information and communication technology (ICT) are mentioned in the document.',
      why: 'Different types of technology (software, hardware, web content, etc.) have different accessibility standards. Knowing the ICT types helps determine which specific 508 standards apply.',
    },
    match_explanation: {
      title: 'Match Explanation',
      icon: '🔗',
      what: 'For each section of the document that matched a 508 standard, the AI explains why that match was made.',
      why: 'The RAG system found text in your document that looks related to specific accessibility standards. Here the AI explains the connection in plain language.',
    },
    match_validation: {
      title: 'Match Validation',
      icon: '✅',
      what: 'The AI double-checks each match to determine if it\'s truly meaningful or just a coincidental text similarity.',
      why: 'Not every text match is a real accessibility requirement. Some matches are false positives (like boilerplate contract language). This step filters out the noise.',
    },
    compliance_analysis: {
      title: 'Compliance Analysis',
      icon: '📋',
      what: 'The AI evaluates whether the document meets Section 508 compliance requirements based on all the evidence gathered so far.',
      why: 'This is the core judgment — pulling together the applicability finding, the matched standards, and the document content to determine if the solicitation is compliant.',
    },
    recommendations: {
      title: 'Recommendations',
      icon: '💡',
      what: 'The AI generates specific, actionable recommendations for improving 508 compliance.',
      why: 'Even compliant documents can be improved. These suggestions help strengthen accessibility requirements in the solicitation.',
    },
    solicitation_summary: {
      title: 'Solicitation Summary',
      icon: '📝',
      what: 'The AI creates a high-level summary of the solicitation and its accessibility posture.',
      why: 'This gives reviewers a quick overview without having to read the entire document.',
    },
    pipeline_processing: {
      title: 'Pipeline Processing',
      icon: '⚙️',
      what: 'The full analysis pipeline is running — this coordinates all the individual analysis steps.',
      why: 'This is the orchestrator that runs each step in sequence and assembles the final result.',
    },
    vector_matching: {
      title: 'Vector Matching',
      icon: '🎯',
      what: 'The system searches for sections of your document that are semantically similar to known 508 standards.',
      why: 'Using AI embeddings, we find the parts of your document that relate to specific accessibility requirements — even if they don\'t use the exact same words.',
    },
    output_generation: {
      title: 'Output Generation',
      icon: '📊',
      what: 'The system compiles all analysis results into the final output.',
      why: 'All the individual findings are assembled into a comprehensive result package.',
    },
  };

  // ─── DOM References ──────────────────────────────────────────────────
  const uploadZone = document.getElementById('upload-zone');
  const fileInput = document.getElementById('file-input');
  const uploadBtn = document.getElementById('upload-btn');
  const uploadStatus = document.getElementById('upload-status');
  const fileList = document.getElementById('file-list');
  const startBtn = document.getElementById('start-btn');
  const pipelineView = document.getElementById('pipeline-view');
  const summaryPanel = document.getElementById('summary-panel');
  const summaryContent = document.getElementById('summary-content');
  const downloadBtn = document.getElementById('download-btn');
  const statusText = document.getElementById('status-text');

  // Settings panel elements
  const settingsToggle = document.getElementById('settings-toggle');
  const settingsDrawer = document.getElementById('settings-drawer');
  const settingApiKey = document.getElementById('setting-api-key');
  const settingModel = document.getElementById('setting-model');
  const settingMaxTokens = document.getElementById('setting-max-tokens');
  const settingTemperature = document.getElementById('setting-temperature');
  const settingTopP = document.getElementById('setting-top-p');
  const tempDisplay = document.getElementById('temp-display');
  const toppDisplay = document.getElementById('topp-display');
  const saveSettingsBtn = document.getElementById('save-settings-btn');
  const settingsStatus = document.getElementById('settings-status');

  // ─── Settings Panel Logic ──────────────────────────────────────────

  // Toggle drawer
  settingsToggle.addEventListener('click', function () {
    settingsDrawer.classList.toggle('open');
  });

  // Range slider live display
  settingTemperature.addEventListener('input', function () {
    tempDisplay.textContent = parseFloat(this.value).toFixed(2);
  });
  settingTopP.addEventListener('input', function () {
    toppDisplay.textContent = parseFloat(this.value).toFixed(2);
  });

  // Load current settings on page load
  async function loadSettings() {
    try {
      var resp = await fetch('/api/settings');
      if (!resp.ok) return;
      var s = await resp.json();

      // Don't overwrite a key the user already typed
      if (s.has_api_key && !settingApiKey.value) {
        settingApiKey.placeholder = 'Key configured (' + s.openai_api_key + ')';
      }
      if (s.openai_model) settingModel.value = s.openai_model;
      if (s.max_tokens) settingMaxTokens.value = String(s.max_tokens);
      if (s.temperature != null) {
        settingTemperature.value = s.temperature;
        tempDisplay.textContent = parseFloat(s.temperature).toFixed(2);
      }
      if (s.top_p != null) {
        settingTopP.value = s.top_p;
        toppDisplay.textContent = parseFloat(s.top_p).toFixed(2);
      }

      updateSettingsIndicator(s.has_api_key);
    } catch (e) {
      console.warn('Could not load settings:', e);
    }
  }

  function updateSettingsIndicator(hasKey) {
    if (hasKey) {
      settingsToggle.classList.add('has-key');
      settingsToggle.innerHTML = '<span class="key-status-dot connected"></span> Settings';
    } else {
      settingsToggle.classList.remove('has-key');
      settingsToggle.innerHTML = '<span class="key-status-dot disconnected"></span> Settings';
    }
  }

  // Save settings
  saveSettingsBtn.addEventListener('click', async function () {
    settingsStatus.textContent = 'Saving…';
    settingsStatus.className = 'settings-status';

    var payload = {
      provider: 'openai',
      openai_model: settingModel.value,
      temperature: parseFloat(settingTemperature.value),
      max_tokens: parseInt(settingMaxTokens.value, 10),
      top_p: parseFloat(settingTopP.value),
    };

    // Only send API key if user typed something new
    if (settingApiKey.value.trim()) {
      payload.openai_api_key = settingApiKey.value.trim();
    }

    try {
      var resp = await fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        var err = await resp.json().catch(function () { return { detail: 'Save failed' }; });
        throw new Error(err.detail || 'Save failed');
      }
      var data = await resp.json();
      settingsStatus.textContent = '✓ Settings saved';
      settingsStatus.className = 'settings-status success';
      updateSettingsIndicator(data.settings.has_api_key);

      // Clear the password field and update placeholder
      if (settingApiKey.value.trim()) {
        settingApiKey.value = '';
        settingApiKey.placeholder = 'Key configured (' + data.settings.openai_api_key + ')';
      }

      // Auto-close after a moment
      setTimeout(function () {
        settingsStatus.textContent = '';
      }, 3000);
    } catch (e) {
      settingsStatus.textContent = '✗ ' + e.message;
      settingsStatus.className = 'settings-status error';
    }
  });

  // Load settings on startup
  loadSettings();

  // ─── Helpers ─────────────────────────────────────────────────────────

  function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    if (bytes < 1024 * 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    return (bytes / (1024 * 1024 * 1024)).toFixed(2) + ' GB';
  }

  function stageName(stage) {
    var desc = stageDescriptions[stage];
    if (desc) return desc.title;
    return stage.replace(/_/g, ' ').replace(/\b\w/g, function (c) { return c.toUpperCase(); });
  }

  function stageIcon(stage) {
    var desc = stageDescriptions[stage];
    return desc ? desc.icon : '⚙️';
  }

  function badgeClass(status) {
    switch (status) {
      case 'in_progress': return 'badge badge-running';
      case 'complete': return 'badge badge-complete';
      case 'error': return 'badge badge-error';
      default: return 'badge badge-pending';
    }
  }

  function badgeLabel(status) {
    switch (status) {
      case 'in_progress': return '⏳ Running';
      case 'complete': return '✅ Complete';
      case 'error': return '❌ Error';
      default: return '⏸ Pending';
    }
  }

  function escapeHtml(str) {
    var div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
  }

  function truncate(str, maxLen) {
    if (!str) return '';
    if (str.length <= maxLen) return str;
    return str.substring(0, maxLen) + '…';
  }

  // ─── JSON Syntax Highlighting ──────────────────────────────────────

  function highlightJson(obj) {
    var jsonStr = JSON.stringify(obj, null, 2);
    if (!jsonStr) return '';
    return jsonStr.replace(
      /("(\\u[\da-fA-F]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)/g,
      function (match) {
        var style = 'color:#e2e8f0';
        if (/^"/.test(match)) {
          if (/:$/.test(match)) {
            style = 'color:#93c5fd';
            return '<span style="' + style + '">' + escapeHtml(match.slice(0, -1)) + '</span>:';
          } else {
            style = 'color:#86efac';
          }
        } else if (/true|false/.test(match)) {
          style = 'color:#fbbf24';
        } else if (/null/.test(match)) {
          style = 'color:#f87171';
        } else {
          style = 'color:#c4b5fd';
        }
        return '<span style="' + style + '">' + escapeHtml(match) + '</span>';
      }
    );
  }


  // ─── File Upload ───────────────────────────────────────────────────

  function handleFileSelection(files) {
    selectedFiles = Array.from(files);
    uploadBtn.disabled = selectedFiles.length === 0;
    uploadStatus.textContent = selectedFiles.length
      ? selectedFiles.length + ' file(s) selected'
      : '';
  }

  uploadZone.addEventListener('click', function () { fileInput.click(); });
  uploadZone.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
  });
  fileInput.addEventListener('change', function () { handleFileSelection(fileInput.files); });

  uploadZone.addEventListener('dragover', function (e) {
    e.preventDefault(); e.stopPropagation(); uploadZone.classList.add('drag-over');
  });
  uploadZone.addEventListener('dragleave', function (e) {
    e.preventDefault(); e.stopPropagation(); uploadZone.classList.remove('drag-over');
  });
  uploadZone.addEventListener('drop', function (e) {
    e.preventDefault(); e.stopPropagation(); uploadZone.classList.remove('drag-over');
    if (e.dataTransfer && e.dataTransfer.files.length) {
      fileInput.files = e.dataTransfer.files;
      handleFileSelection(e.dataTransfer.files);
    }
  });

  uploadBtn.addEventListener('click', async function () {
    if (selectedFiles.length === 0) return;
    uploadBtn.disabled = true;
    uploadStatus.textContent = 'Uploading…';
    var formData = new FormData();
    selectedFiles.forEach(function (file) { formData.append('files', file); });
    try {
      var response = await fetch('/api/upload', { method: 'POST', body: formData });
      if (!response.ok) {
        var err = await response.json().catch(function () { return { detail: 'Upload failed' }; });
        throw new Error(err.detail || 'Upload failed');
      }
      var data = await response.json();
      currentSolicitationId = data.solicitation_id;
      renderFileList(data.files);
      uploadStatus.textContent = 'Upload complete!';
      startBtn.disabled = false;
      statusText.textContent = 'Files uploaded — click Start Analysis to begin.';
      fileInput.value = '';
      selectedFiles = [];
    } catch (err) {
      uploadStatus.textContent = 'Error: ' + err.message;
      uploadBtn.disabled = false;
    }
  });

  function renderFileList(files) {
    fileList.innerHTML = '';
    files.forEach(function (f) {
      var li = document.createElement('li');
      li.className = 'file-item';
      li.innerHTML =
        '<span class="file-icon">' + (f.name.endsWith('.pdf') ? '📄' : '📝') + '</span>' +
        '<span class="file-name">' + escapeHtml(f.name) + '</span>' +
        '<span class="file-size">' + formatFileSize(f.size_bytes) + '</span>';
      fileList.appendChild(li);
    });
  }

  // ─── Start Run ─────────────────────────────────────────────────────

  startBtn.addEventListener('click', async function () {
    if (!currentSolicitationId || runInProgress) return;
    setRunInProgress(true);
    statusText.textContent = 'Starting analysis…';
    pipelineView.innerHTML = '';
    summaryPanel.classList.remove('visible');
    summaryContent.innerHTML = '';
    downloadBtn.classList.remove('visible');
    try {
      var response = await fetch('/api/run/' + currentSolicitationId, { method: 'POST' });
      if (!response.ok) {
        var err = await response.json().catch(function () { return { detail: 'Failed to start run' }; });
        throw new Error(err.detail || 'Failed to start run');
      }
      var data = await response.json();
      currentRunId = data.run_id;
      statusText.textContent = 'Analysis in progress — processing ' + data.file_count + ' file(s)…';
      connectSSE(currentRunId);
    } catch (err) {
      statusText.textContent = 'Error: ' + err.message;
      setRunInProgress(false);
    }
  });

  function setRunInProgress(inProgress) {
    runInProgress = inProgress;
    startBtn.disabled = inProgress || !currentSolicitationId;
    uploadBtn.disabled = inProgress;
  }

  // ─── SSE Streaming ─────────────────────────────────────────────────

  function connectSSE(runId) {
    if (eventSource) eventSource.close();
    eventSource = new EventSource('/api/run/' + runId + '/stream');
    eventSource.addEventListener('stage_event', function (e) {
      try { handleStageEvent(JSON.parse(e.data)); }
      catch (err) { console.error('Failed to parse stage_event:', err); }
    });
    eventSource.addEventListener('done', function (e) {
      try { handleRunDone(JSON.parse(e.data)); }
      catch (err) { console.error('Failed to parse done event:', err); }
      eventSource.close();
      eventSource = null;
    });
    eventSource.onerror = function () { console.warn('SSE connection error'); };
  }


  // ─── Stage Event Handling ──────────────────────────────────────────

  function handleStageEvent(event) {
    var fileName = extractFileName(event.file);
    var accordion = getOrCreateDocAccordion(fileName);
    var stageCard = getOrCreateStageCard(accordion, event.stage);

    updateStageBadge(stageCard, event.status);

    var body = stageCard.querySelector('.stage-card-body');

    if (event.status === 'in_progress') {
      if (!body.querySelector('.spinner')) {
        body.innerHTML = '';
        var spinner = document.createElement('div');
        spinner.className = 'stage-running-indicator';
        spinner.innerHTML = '<div class="spinner"></div><span>Analyzing…</span>';
        body.appendChild(spinner);
        body.classList.add('open');
      }
    }

    if (event.status === 'complete' && event.result) {
      renderStageResult(body, event.stage, event.result);
    }

    if (event.status === 'error') {
      body.innerHTML = '<div class="stage-error-msg">❌ ' + escapeHtml(event.error || 'Unknown error') + '</div>';
      body.classList.add('open');
    }

    if (event.llm_interaction) {
      renderLLMInteraction(body, event.llm_interaction);
    }

    if (event.stage === 'document_loading' && event.status === 'complete' && event.result && event.result.full_text) {
      documentTexts[fileName] = {
        text: event.result.full_text,
        charCount: event.result.text_length || event.result.full_text.length,
        pageCount: event.result.metadata ? event.result.metadata.page_count : null,
      };
      ensureViewToggle(accordion, fileName);
    }

    if (event.stage === 'pipeline_processing' && event.status === 'complete' && event.result) {
      pipelineResults[fileName] = event.result;
      ensureViewToggle(accordion, fileName);
    }

    statusText.textContent = stageIcon(event.stage) + ' ' + stageName(event.stage) + ' — ' + badgeLabel(event.status) + ' — ' + fileName;
  }

  function extractFileName(filePath) {
    if (!filePath) return 'unknown';
    return filePath.replace(/\\/g, '/').split('/').pop();
  }

  // ─── Document Accordion ────────────────────────────────────────────

  function getOrCreateDocAccordion(fileName) {
    var id = 'doc-' + fileName.replace(/[^a-zA-Z0-9]/g, '_');
    var existing = document.getElementById(id);
    if (existing) return existing;

    var accordion = document.createElement('div');
    accordion.className = 'doc-accordion';
    accordion.id = id;

    var header = document.createElement('div');
    header.className = 'doc-accordion-header expanded';
    header.innerHTML = '<span class="chevron">▶</span> <span>📄 ' + escapeHtml(fileName) + '</span>';

    var body = document.createElement('div');
    body.className = 'doc-accordion-body open';

    header.addEventListener('click', function () {
      header.classList.toggle('expanded');
      body.classList.toggle('open');
    });

    accordion.appendChild(header);
    accordion.appendChild(body);
    pipelineView.appendChild(accordion);
    return accordion;
  }

  // ─── Stage Card ────────────────────────────────────────────────────

  function getOrCreateStageCard(accordion, stage) {
    var body = accordion.querySelector('.doc-accordion-body');
    var cardId = accordion.id + '-stage-' + stage;
    var existing = document.getElementById(cardId);
    if (existing) return existing;

    var desc = stageDescriptions[stage] || {};
    var card = document.createElement('div');
    card.className = 'stage-card';
    card.id = cardId;

    // Stage number (count existing cards + 1)
    var stagesContainer = body.querySelector('.stages-container');
    if (!stagesContainer) {
      stagesContainer = document.createElement('div');
      stagesContainer.className = 'stages-container';
      body.appendChild(stagesContainer);
    }
    var stepNum = stagesContainer.querySelectorAll('.stage-card').length + 1;

    var header = document.createElement('div');
    header.className = 'stage-card-header';
    header.innerHTML =
      '<span class="chevron">▶</span> ' +
      '<span class="stage-step-num">Step ' + stepNum + '</span> ' +
      '<span>' + (desc.icon || '⚙️') + ' ' + escapeHtml(stageName(stage)) + '</span> ' +
      '<span class="badge badge-pending" data-badge>⏸ Pending</span>';

    var cardBody = document.createElement('div');
    cardBody.className = 'stage-card-body';

    // Add the stage description block
    if (desc.what) {
      var descBlock = document.createElement('div');
      descBlock.className = 'stage-description';
      descBlock.innerHTML =
        '<div class="stage-desc-what">' + escapeHtml(desc.what) + '</div>' +
        '<div class="stage-desc-why"><span class="why-label">Why this matters:</span> ' + escapeHtml(desc.why) + '</div>';
      cardBody.appendChild(descBlock);
    }

    header.addEventListener('click', function () {
      header.querySelector('.chevron').classList.toggle('expanded');
      cardBody.classList.toggle('open');
    });

    card.appendChild(header);
    card.appendChild(cardBody);
    stagesContainer.appendChild(card);
    return card;
  }

  function updateStageBadge(stageCard, status) {
    var badge = stageCard.querySelector('[data-badge]');
    if (badge) {
      badge.className = badgeClass(status);
      badge.textContent = badgeLabel(status);
    }
  }


  // ─── Friendly Stage Result Rendering ───────────────────────────────

  function renderStageResult(body, stage, result) {
    var spinner = body.querySelector('.stage-running-indicator');
    if (spinner) spinner.remove();

    var resultDiv = body.querySelector('.stage-result');
    if (!resultDiv) {
      resultDiv = document.createElement('div');
      resultDiv.className = 'stage-result';
      // Insert after the description block if present
      var descBlock = body.querySelector('.stage-description');
      if (descBlock) {
        descBlock.after(resultDiv);
      } else {
        body.insertBefore(resultDiv, body.firstChild);
      }
    }

    resultDiv.innerHTML = '';

    // Render a friendly summary based on stage type
    var friendlyHtml = buildFriendlySummary(stage, result);
    if (friendlyHtml) {
      var friendlyDiv = document.createElement('div');
      friendlyDiv.className = 'friendly-summary';
      friendlyDiv.innerHTML = friendlyHtml;
      resultDiv.appendChild(friendlyDiv);
    }

    // Add a "View Raw Data" toggle for power users
    var rawToggle = document.createElement('button');
    rawToggle.className = 'raw-toggle-btn';
    rawToggle.textContent = '{ } View Raw Data';
    var rawDiv = document.createElement('div');
    rawDiv.className = 'json-display hidden';
    rawDiv.innerHTML = highlightJson(result);

    rawToggle.addEventListener('click', function () {
      rawDiv.classList.toggle('hidden');
      rawToggle.textContent = rawDiv.classList.contains('hidden') ? '{ } View Raw Data' : '{ } Hide Raw Data';
    });

    resultDiv.appendChild(rawToggle);
    resultDiv.appendChild(rawDiv);
    body.classList.add('open');
  }

  /** Build a friendly HTML summary for a given stage and its result data. */
  function buildFriendlySummary(stage, result) {
    switch (stage) {
      case 'document_loading':
        return buildDocLoadingSummary(result);
      case 'applicability_analysis':
        return buildApplicabilitySummary(result);
      case 'ict_analysis':
        return buildIctSummary(result);
      case 'match_explanation':
        return buildMatchExplanationSummary(result);
      case 'match_validation':
        return buildMatchValidationSummary(result);
      case 'compliance_analysis':
        return buildComplianceSummary(result);
      case 'recommendations':
        return buildRecommendationsSummary(result);
      case 'solicitation_summary':
        return buildSolicitationSummarySummary(result);
      case 'pipeline_processing':
        return buildPipelineProcessingSummary(result);
      default:
        return buildGenericSummary(result);
    }
  }

  function buildDocLoadingSummary(r) {
    var meta = r.metadata || {};
    var sizeMb = meta.file_size_mb;
    var pages = meta.page_count;
    var chars = r.text_length || 0;

    var html = '<div class="summary-cards">';
    html += summaryCard('📏', 'Text Length', chars.toLocaleString() + ' characters');
    if (sizeMb != null) html += summaryCard('💾', 'File Size', sizeMb.toFixed(2) + ' MB');
    if (pages != null) html += summaryCard('📑', 'Pages', pages);
    if (meta.file_name) html += summaryCard('📄', 'File', meta.file_name);
    html += '</div>';
    return html;
  }

  function buildApplicabilitySummary(r) {
    var applicable = r.is_508_applicable;
    var confidence = r.confidence_score || r.confidence;
    var explanation = r.explanation || r.reasoning || '';

    var verdictClass = applicable ? 'verdict-yes' : 'verdict-no';
    var verdictText = applicable ? 'Yes — Section 508 applies' : 'No — Section 508 does not apply';
    var verdictIcon = applicable ? '✅' : '❌';

    var html = '<div class="verdict-banner ' + verdictClass + '">';
    html += '<span class="verdict-icon">' + verdictIcon + '</span>';
    html += '<div class="verdict-text">' + verdictText + '</div>';
    if (confidence != null) {
      var pct = (typeof confidence === 'number' && confidence <= 1) ? (confidence * 100).toFixed(0) : confidence;
      html += '<div class="verdict-confidence">Confidence: ' + pct + '%</div>';
    }
    html += '</div>';

    if (explanation) {
      html += '<div class="summary-explanation">' + escapeHtml(explanation) + '</div>';
    }

    return html;
  }

  function buildIctSummary(r) {
    // ICT types can be in various shapes — handle common ones
    var types = r.ict_types || r.types || r.items || [];
    if (typeof types === 'string') types = [types];
    if (!Array.isArray(types)) {
      // Try to extract from object keys
      types = Object.keys(r).filter(function (k) { return k !== 'text_response' && r[k]; });
    }

    if (types.length === 0) {
      return '<div class="summary-note">No specific ICT types were identified in this document.</div>';
    }

    var html = '<div class="summary-note">The following types of information and communication technology were detected:</div>';
    html += '<div class="ict-chips">';
    types.forEach(function (t) {
      var label = typeof t === 'object' ? (t.type || t.name || JSON.stringify(t)) : String(t);
      html += '<span class="ict-chip">' + escapeHtml(label) + '</span>';
    });
    html += '</div>';
    return html;
  }

  function buildMatchExplanationSummary(r) {
    var explanation = r.explanation || r.text_response || '';
    var chunk = r.chunk_text || r.document_chunk || '';
    var standard = r.matched_standard || r.standard || '';

    var html = '';
    if (chunk) {
      html += '<div class="match-pair">';
      html += '<div class="match-pair-label">Document text that was matched:</div>';
      html += '<div class="match-pair-value">' + escapeHtml(truncate(chunk, 400)) + '</div>';
      html += '</div>';
    }
    if (standard) {
      html += '<div class="match-pair">';
      html += '<div class="match-pair-label">508 Standard it matched to:</div>';
      html += '<div class="match-pair-value">' + escapeHtml(truncate(standard, 400)) + '</div>';
      html += '</div>';
    }
    if (explanation) {
      html += '<div class="summary-explanation"><span class="explanation-label">AI Explanation:</span> ' + escapeHtml(explanation) + '</div>';
    }
    return html || '<div class="summary-note">Match explanation details are in the raw data below.</div>';
  }

  function buildMatchValidationSummary(r) {
    var meaningful = r.is_meaningful_match;
    var reasoning = r.reasoning || r.llm_validation_reasoning || r.explanation || '';

    if (meaningful === undefined && r.is_meaningful !== undefined) meaningful = r.is_meaningful;

    var html = '';
    if (meaningful !== undefined) {
      var cls = meaningful ? 'verdict-yes' : 'verdict-no';
      var icon = meaningful ? '✅' : '⚠️';
      var text = meaningful ? 'This is a meaningful match' : 'This match is not meaningful (likely a false positive)';
      html += '<div class="verdict-banner ' + cls + ' verdict-sm">';
      html += '<span class="verdict-icon">' + icon + '</span>';
      html += '<div class="verdict-text">' + text + '</div>';
      html += '</div>';
    }
    if (reasoning) {
      html += '<div class="summary-explanation">' + escapeHtml(reasoning) + '</div>';
    }
    return html || '<div class="summary-note">Validation details are in the raw data below.</div>';
  }

  function buildComplianceSummary(r) {
    var compliant = r.is_compliant;
    var scoreObj = r.overall_compliance_score;
    var score;
    if (scoreObj != null && typeof scoreObj === 'object') {
      score = scoreObj.overall_score;
    } else if (typeof scoreObj === 'number') {
      score = scoreObj;
    }
    var explanation = r.explanation || r.compliance_explanation || r.reasoning || '';
    var gaps = r.compliance_gaps || r.gaps || [];

    var html = '';
    if (compliant !== undefined) {
      var cls = compliant ? 'verdict-yes' : 'verdict-no';
      var icon = compliant ? '✅' : '❌';
      var text = compliant ? 'Document appears compliant with Section 508' : 'Document may have compliance gaps';
      html += '<div class="verdict-banner ' + cls + '">';
      html += '<span class="verdict-icon">' + icon + '</span>';
      html += '<div class="verdict-text">' + text + '</div>';
      if (score != null) {
        html += '<div class="verdict-confidence">Score: ' + (typeof score === 'number' ? (score * 100).toFixed(0) + '%' : score) + '</div>';
      }
      html += '</div>';
    }

    if (explanation) {
      html += '<div class="summary-explanation">' + escapeHtml(explanation) + '</div>';
    }

    if (Array.isArray(gaps) && gaps.length > 0) {
      html += '<div class="summary-note" style="margin-top:8px;font-weight:600;">Compliance Gaps Found:</div>';
      html += '<ul class="summary-list">';
      gaps.forEach(function (g) {
        var text = typeof g === 'string' ? g : (g.description || g.gap || JSON.stringify(g));
        html += '<li>' + escapeHtml(text) + '</li>';
      });
      html += '</ul>';
    }

    return html || '<div class="summary-note">Compliance analysis details are in the raw data below.</div>';
  }

  function buildRecommendationsSummary(r) {
    var recs = r.recommendations || r.items || [];
    if (typeof recs === 'string') {
      return '<div class="summary-explanation">' + escapeHtml(recs) + '</div>';
    }
    if (!Array.isArray(recs) || recs.length === 0) {
      // Try to find recommendations in the result
      if (r.text_response) {
        return '<div class="summary-explanation">' + escapeHtml(r.text_response) + '</div>';
      }
      return '<div class="summary-note">No specific recommendations were generated.</div>';
    }

    var html = '<div class="summary-note">The AI suggests the following improvements:</div>';
    html += '<ul class="summary-list recommendations-list">';
    recs.forEach(function (rec, i) {
      var text = typeof rec === 'string' ? rec : (rec.recommendation || rec.description || rec.text || JSON.stringify(rec));
      html += '<li><span class="rec-num">' + (i + 1) + '</span> ' + escapeHtml(text) + '</li>';
    });
    html += '</ul>';
    return html;
  }

  function buildSolicitationSummarySummary(r) {
    var summary = r.summary || r.text_response || r.solicitation_summary || '';
    if (typeof summary === 'object') summary = JSON.stringify(summary);
    if (summary) {
      return '<div class="summary-explanation">' + escapeHtml(summary) + '</div>';
    }
    return '<div class="summary-note">Summary details are in the raw data below.</div>';
  }

  function buildPipelineProcessingSummary(r) {
    var applicable = extractNestedField(r, 'is_508_applicable');
    var compliant = extractNestedField(r, 'is_compliant');
    var scoreObj = r.overall_compliance_score;
    var score;
    if (scoreObj != null && typeof scoreObj === 'object') score = scoreObj.overall_score;
    else if (typeof scoreObj === 'number') score = scoreObj;

    var matchCount = 0;
    var meaningfulCount = 0;
    var matches = r.matches || [];
    if (Array.isArray(matches)) {
      matchCount = matches.length;
      meaningfulCount = matches.filter(function (m) { return m.is_meaningful_match; }).length;
    }

    var stats = r.processing_stats || {};

    var html = '<div class="pipeline-overview">';
    html += '<div class="pipeline-overview-title">Analysis Complete</div>';
    html += '<div class="summary-cards">';

    // Applicability
    if (applicable !== undefined) {
      html += summaryCard(applicable ? '✅' : '❌', '508 Applicable', applicable ? 'Yes' : 'No');
    }
    // Compliance
    if (compliant !== undefined) {
      html += summaryCard(compliant ? '✅' : '⚠️', 'Compliant', compliant ? 'Yes' : 'No');
    }
    // Score
    if (score != null) {
      var pct = typeof score === 'number' ? (score <= 1 ? (score * 100).toFixed(0) + '%' : score) : score;
      html += summaryCard('🎯', 'Score', pct);
    }
    // Matches
    if (matchCount > 0) {
      html += summaryCard('🔗', 'RAG Matches', matchCount + ' (' + meaningfulCount + ' meaningful)');
    }
    // Processing time
    if (stats.processing_time_ms) {
      var secs = (stats.processing_time_ms / 1000).toFixed(1);
      html += summaryCard('⏱', 'Processing Time', secs + 's');
    }

    html += '</div></div>';
    return html;
  }

  function buildGenericSummary(r) {
    // For unknown stages, try to pull out any obvious summary fields
    var text = r.summary || r.explanation || r.text_response || r.description || '';
    if (text) {
      return '<div class="summary-explanation">' + escapeHtml(typeof text === 'string' ? text : JSON.stringify(text)) + '</div>';
    }
    return null; // Will just show raw JSON
  }

  /** Helper to build a small summary metric card. */
  function summaryCard(icon, label, value) {
    return '<div class="summary-metric">' +
      '<div class="summary-metric-icon">' + icon + '</div>' +
      '<div class="summary-metric-label">' + escapeHtml(label) + '</div>' +
      '<div class="summary-metric-value">' + escapeHtml(String(value)) + '</div>' +
      '</div>';
  }


  // ─── LLM Interaction Rendering (Friendly) ──────────────────────────

  function renderLLMInteraction(body, interaction) {
    var section = document.createElement('div');
    section.className = 'llm-section';

    var desc = stageDescriptions[interaction.stage] || {};
    var methodLabel = interaction.method
      ? interaction.method.replace(/_/g, ' ').replace(/\b\w/g, function (c) { return c.toUpperCase(); })
      : interaction.stage;

    // Header
    var header = document.createElement('div');
    header.className = 'llm-section-header';
    header.innerHTML =
      '<span class="chevron">▶</span> ' +
      '🤖 AI Call: ' + escapeHtml(methodLabel);

    var sectionBody = document.createElement('div');
    sectionBody.className = 'llm-section-body';

    header.addEventListener('click', function () {
      header.querySelector('.chevron').classList.toggle('expanded');
      sectionBody.classList.toggle('open');
    });

    // Friendly description of what the AI was asked
    var aiDesc = document.createElement('div');
    aiDesc.className = 'llm-friendly-desc';
    aiDesc.textContent = desc.what || 'The AI was asked to analyze the document for this stage.';
    sectionBody.appendChild(aiDesc);

    // Meta info bar
    var meta = document.createElement('div');
    meta.className = 'llm-meta-bar';
    var metaParts = [];
    if (interaction.model_id) metaParts.push('🧠 ' + interaction.model_id);
    if (interaction.latency_ms) metaParts.push('⏱ ' + (interaction.latency_ms / 1000).toFixed(1) + 's');
    if (interaction.input_text_length) metaParts.push('📏 ' + interaction.input_text_length.toLocaleString() + ' chars input');
    meta.textContent = metaParts.join('  ·  ');
    sectionBody.appendChild(meta);

    // Expandable prompt
    if (interaction.prompt_text) {
      var promptSection = document.createElement('div');
      promptSection.className = 'llm-expandable';

      var promptToggle = document.createElement('button');
      promptToggle.className = 'llm-expand-btn';
      promptToggle.textContent = '📝 View Exact Prompt Sent to AI';

      var promptContent = document.createElement('div');
      promptContent.className = 'llm-text hidden';
      promptContent.textContent = interaction.prompt_text;

      promptToggle.addEventListener('click', function () {
        promptContent.classList.toggle('hidden');
        promptToggle.textContent = promptContent.classList.contains('hidden')
          ? '📝 View Exact Prompt Sent to AI'
          : '📝 Hide Prompt';
      });

      promptSection.appendChild(promptToggle);
      promptSection.appendChild(promptContent);
      sectionBody.appendChild(promptSection);
    }

    // Expandable raw response
    if (interaction.raw_response) {
      var responseSection = document.createElement('div');
      responseSection.className = 'llm-expandable';

      var responseToggle = document.createElement('button');
      responseToggle.className = 'llm-expand-btn llm-expand-btn-response';
      responseToggle.textContent = '💬 View Raw AI Response';

      var responseContent = document.createElement('div');
      responseContent.className = 'llm-text hidden';
      responseContent.textContent = interaction.raw_response;

      responseToggle.addEventListener('click', function () {
        responseContent.classList.toggle('hidden');
        responseToggle.textContent = responseContent.classList.contains('hidden')
          ? '💬 View Raw AI Response'
          : '💬 Hide Raw Response';
      });

      responseSection.appendChild(responseToggle);
      responseSection.appendChild(responseContent);
      sectionBody.appendChild(responseSection);
    }

    section.appendChild(header);
    section.appendChild(sectionBody);
    body.appendChild(section);
  }

  // ─── Document Viewer & View Toggle ─────────────────────────────────

  function ensureViewToggle(accordion, fileName) {
    var body = accordion.querySelector('.doc-accordion-body');
    if (body.querySelector('.view-toggle')) {
      var ragContainer = body.querySelector('.rag-matches-wrapper');
      if (ragContainer && pipelineResults[fileName]) {
        renderRAGMatches(ragContainer, pipelineResults[fileName]);
      }
      return;
    }

    var toggle = document.createElement('div');
    toggle.className = 'view-toggle';

    var stagesBtn = document.createElement('button');
    stagesBtn.textContent = '⚙️ Stages';
    stagesBtn.className = 'active';

    var ragBtn = document.createElement('button');
    ragBtn.textContent = '🔗 RAG Matches';

    var docBtn = document.createElement('button');
    docBtn.textContent = '📄 Document';

    toggle.appendChild(stagesBtn);
    toggle.appendChild(ragBtn);
    toggle.appendChild(docBtn);

    var viewer = document.createElement('div');
    viewer.className = 'doc-viewer-container hidden';
    var docData = documentTexts[fileName];
    if (docData) {
      var metaDiv = document.createElement('div');
      metaDiv.className = 'doc-viewer-meta';
      var metaText = docData.charCount.toLocaleString() + ' characters';
      if (docData.pageCount) metaText += ' · ' + docData.pageCount + ' page(s)';
      metaDiv.textContent = metaText;
      viewer.appendChild(metaDiv);
      var textDiv = document.createElement('div');
      textDiv.className = 'doc-viewer';
      textDiv.textContent = docData.text;
      viewer.appendChild(textDiv);
    }

    var ragWrapper = document.createElement('div');
    ragWrapper.className = 'rag-matches-wrapper hidden';
    if (pipelineResults[fileName]) {
      renderRAGMatches(ragWrapper, pipelineResults[fileName]);
    } else {
      ragWrapper.innerHTML = '<p class="text-muted text-sm" style="text-align:center;padding:24px 0;">RAG match data will appear here after pipeline processing completes.</p>';
    }

    var stagesContainer = body.querySelector('.stages-container');

    function setActive(activeBtn) {
      [stagesBtn, ragBtn, docBtn].forEach(function (b) { b.classList.remove('active'); });
      activeBtn.classList.add('active');
    }

    stagesBtn.addEventListener('click', function () {
      setActive(stagesBtn);
      if (stagesContainer) stagesContainer.classList.remove('hidden');
      ragWrapper.classList.add('hidden');
      viewer.classList.add('hidden');
    });
    ragBtn.addEventListener('click', function () {
      setActive(ragBtn);
      if (stagesContainer) stagesContainer.classList.add('hidden');
      ragWrapper.classList.remove('hidden');
      viewer.classList.add('hidden');
    });
    docBtn.addEventListener('click', function () {
      setActive(docBtn);
      if (stagesContainer) stagesContainer.classList.add('hidden');
      ragWrapper.classList.add('hidden');
      viewer.classList.remove('hidden');
    });

    body.insertBefore(viewer, body.firstChild);
    body.insertBefore(ragWrapper, body.firstChild);
    body.insertBefore(toggle, body.firstChild);
  }


  // ─── RAG Matches Rendering ──────────────────────────────────────────

  function renderRAGMatches(container, result) {
    container.innerHTML = '';
    var matches = result.matches || [];
    var matchesFound = result.matches_found || matches.length;
    var matchStrength = result.vector_match_strength || 'Unknown';
    var stats = result.processing_stats || {};

    var meaningfulCount = matches.filter(function (m) { return m.is_meaningful_match; }).length;

    var meta = document.createElement('div');
    meta.className = 'rag-matches-meta';
    meta.innerHTML =
      '<span class="meta-item">📊 <strong>' + matchesFound + '</strong> match(es)</span>' +
      '<span class="meta-item">✅ <strong>' + meaningfulCount + '</strong> meaningful</span>' +
      '<span class="meta-item">⚡ Strength: <strong>' + escapeHtml(matchStrength) + '</strong></span>' +
      (stats.average_match_quality != null
        ? '<span class="meta-item">🎯 Avg quality: <strong>' + (stats.average_match_quality * 100).toFixed(0) + '%</strong></span>'
        : '') +
      (stats.processing_time_ms != null
        ? '<span class="meta-item">⏱ ' + stats.processing_time_ms + 'ms</span>'
        : '');
    container.appendChild(meta);

    if (matches.length === 0) {
      var empty = document.createElement('p');
      empty.className = 'text-muted text-sm';
      empty.style.textAlign = 'center';
      empty.style.padding = '24px 0';
      empty.textContent = 'No RAG matches were found for this document.';
      container.appendChild(empty);
      return;
    }

    var matchesContainer = document.createElement('div');
    matchesContainer.className = 'rag-matches-container';

    matches.forEach(function (match, idx) {
      var isMeaningful = match.is_meaningful_match;
      var isFP = match.false_positive_pattern_matched || match.kaspersky_clause_detected || match.contract_boilerplate_detected;

      var card = document.createElement('div');
      card.className = 'match-card ' + (isFP ? 'not-meaningful' : (isMeaningful ? 'meaningful' : 'not-meaningful'));

      var header = document.createElement('div');
      header.className = 'match-card-header';

      var qualityPct = ((match.match_quality_score || 0) * 100).toFixed(0);
      var scoreColor = qualityPct >= 80 ? '#10b981' : (qualityPct >= 50 ? '#f59e0b' : '#ef4444');

      var badgeHtml = isFP
        ? '<span class="match-badge match-badge-fp">False Positive</span>'
        : (isMeaningful
          ? '<span class="match-badge match-badge-meaningful">Meaningful</span>'
          : '<span class="match-badge match-badge-not-meaningful">Not Meaningful</span>');

      header.innerHTML =
        '<span class="chevron">▶</span> ' +
        '<span>Match #' + (idx + 1) + '</span> ' +
        badgeHtml +
        '<span style="margin-left:auto;font-size:12px;color:var(--clr-muted);">' +
        'Quality: <span class="match-score-bar"><span class="match-score-fill" style="width:' + qualityPct + '%;background:' + scoreColor + '"></span></span> ' +
        qualityPct + '%</span>';

      var cardBody = document.createElement('div');
      cardBody.className = 'match-card-body';

      header.addEventListener('click', function () {
        header.querySelector('.chevron').classList.toggle('expanded');
        cardBody.classList.toggle('open');
      });

      var grid = document.createElement('div');
      grid.className = 'match-grid';
      grid.innerHTML =
        '<div class="match-field">' +
        '<div class="match-field-label">Document Chunk</div>' +
        '<div class="match-field-value">' + escapeHtml(truncate(match.chunk_text, 500)) + '</div>' +
        '</div>' +
        '<div class="match-field">' +
        '<div class="match-field-label">Matched 508 Standard</div>' +
        '<div class="match-field-value">' + escapeHtml(truncate(match.matched_standard, 500)) + '</div>' +
        '</div>';
      cardBody.appendChild(grid);

      if (match.explanation) {
        cardBody.innerHTML += '<div class="match-field"><div class="match-field-label">LLM Explanation</div><div class="match-field-value">' + escapeHtml(match.explanation) + '</div></div>';
      }
      if (match.llm_validation_reasoning) {
        cardBody.innerHTML += '<div class="match-field"><div class="match-field-label">Validation Reasoning</div><div class="match-field-value">' + escapeHtml(match.llm_validation_reasoning) + '</div></div>';
      }

      // Tags
      var tags = document.createElement('div');
      tags.className = 'match-tags';
      tags.innerHTML += '<span class="match-tag">Similarity: ' + (match.similarity_score != null ? match.similarity_score.toFixed(3) : '—') + '</span>';
      if (match.chunk_relevance_category) {
        var catClass = match.chunk_relevance_category === 'requirement' ? 'tag-green' : (match.chunk_relevance_category === 'false_positive' ? 'tag-red' : 'tag-blue');
        tags.innerHTML += '<span class="match-tag ' + catClass + '">' + escapeHtml(match.chunk_relevance_category) + '</span>';
      }
      if (match.matched_standard_category) tags.innerHTML += '<span class="match-tag tag-blue">' + escapeHtml(match.matched_standard_category) + '</span>';
      if (match.specific_508_section) tags.innerHTML += '<span class="match-tag tag-green">§ ' + escapeHtml(match.specific_508_section) + '</span>';
      if (match.wcag_level_mentioned) tags.innerHTML += '<span class="match-tag tag-green">WCAG ' + escapeHtml(match.wcag_level_mentioned) + '</span>';
      if (match.explicit_accessibility_mention) tags.innerHTML += '<span class="match-tag tag-green">Explicit 508 Mention</span>';
      if (match.accessibility_terms_found) tags.innerHTML += '<span class="match-tag tag-green">' + escapeHtml(match.accessibility_terms_found) + '</span>';
      if (match.compliance_relationship_type) tags.innerHTML += '<span class="match-tag tag-blue">' + escapeHtml(match.compliance_relationship_type) + '</span>';
      if (match.vendor_responsibility_level && match.vendor_responsibility_level !== 'unknown') {
        var vrClass = match.vendor_responsibility_level === 'high' ? 'tag-amber' : 'tag-blue';
        tags.innerHTML += '<span class="match-tag ' + vrClass + '">Vendor: ' + escapeHtml(match.vendor_responsibility_level) + '</span>';
      }
      if (match.kaspersky_clause_detected) tags.innerHTML += '<span class="match-tag tag-red">Kaspersky Clause</span>';
      if (match.admin_language_detected) tags.innerHTML += '<span class="match-tag tag-amber">Admin Language</span>';
      if (match.contract_boilerplate_detected) tags.innerHTML += '<span class="match-tag tag-amber">Boilerplate</span>';
      cardBody.appendChild(tags);

      card.appendChild(header);
      card.appendChild(cardBody);
      matchesContainer.appendChild(card);
    });

    container.appendChild(matchesContainer);
  }

  // ─── Run Completion ────────────────────────────────────────────────

  function handleRunDone(data) {
    setRunInProgress(false);
    if (data.status === 'complete') {
      statusText.textContent = '🎉 Analysis complete!';
      downloadBtn.classList.add('visible');
      fetchAndRenderSummary(currentRunId);
    } else if (data.status === 'error') {
      statusText.textContent = 'Analysis finished with errors.';
      downloadBtn.classList.add('visible');
      fetchAndRenderSummary(currentRunId);
    } else {
      statusText.textContent = 'Analysis finished — status: ' + data.status;
    }
  }

  async function fetchAndRenderSummary(runId) {
    try {
      var response = await fetch('/api/run/' + runId + '/results');
      if (!response.ok) return;
      var results = await response.json();
      renderSummary(results);
    } catch (err) {
      console.error('Error fetching results:', err);
    }
  }

  function renderSummary(results) {
    summaryContent.innerHTML = '';
    if (!results.files || results.files.length === 0) {
      summaryContent.innerHTML = '<p class="text-muted text-sm">No file results available.</p>';
      summaryPanel.classList.add('visible');
      return;
    }

    var table = document.createElement('table');
    table.className = 'summary-table';
    var thead = document.createElement('thead');
    var headerRow = document.createElement('tr');
    ['File', 'Applicable', 'Compliant', 'Score', 'Stages'].forEach(function (col) {
      var th = document.createElement('th');
      th.textContent = col;
      headerRow.appendChild(th);
    });
    thead.appendChild(headerRow);
    table.appendChild(thead);

    var tbody = document.createElement('tbody');
    results.files.forEach(function (fileResult) {
      var row = document.createElement('tr');
      var finalResult = fileResult.final_result || {};

      var tdFile = document.createElement('td');
      tdFile.textContent = extractFileName(fileResult.file_name);
      row.appendChild(tdFile);

      var tdApplicable = document.createElement('td');
      var isApplicable = extractNestedField(finalResult, 'is_508_applicable');
      if (isApplicable === true) { tdApplicable.className = 'compliance-yes'; tdApplicable.textContent = 'Yes'; }
      else if (isApplicable === false) { tdApplicable.className = 'compliance-no'; tdApplicable.textContent = 'No'; }
      else { tdApplicable.textContent = '—'; }
      row.appendChild(tdApplicable);

      var tdCompliant = document.createElement('td');
      var isCompliant = extractNestedField(finalResult, 'is_compliant');
      if (isCompliant === true) { tdCompliant.className = 'compliance-yes'; tdCompliant.textContent = 'Yes'; }
      else if (isCompliant === false) { tdCompliant.className = 'compliance-no'; tdCompliant.textContent = 'No'; }
      else { tdCompliant.textContent = '—'; }
      row.appendChild(tdCompliant);

      var tdScore = document.createElement('td');
      var scoreObj = finalResult.overall_compliance_score;
      var score;
      if (scoreObj != null && typeof scoreObj === 'object') score = scoreObj.overall_score;
      else if (typeof scoreObj === 'number') score = scoreObj;
      else score = finalResult.confidence_score;
      if (score != null && typeof score === 'object') score = null;
      tdScore.textContent = score != null ? (typeof score === 'number' ? score.toFixed(2) : String(score)) : '—';
      row.appendChild(tdScore);

      var tdStages = document.createElement('td');
      tdStages.textContent = fileResult.stages ? fileResult.stages.length : 0;
      row.appendChild(tdStages);

      tbody.appendChild(row);
    });

    table.appendChild(tbody);
    summaryContent.appendChild(table);
    summaryPanel.classList.add('visible');
  }

  function extractNestedField(obj, fieldName) {
    if (obj == null || typeof obj !== 'object') return undefined;
    if (fieldName in obj) return obj[fieldName];
    for (var key in obj) {
      if (Object.prototype.hasOwnProperty.call(obj, key)) {
        var found = extractNestedField(obj[key], fieldName);
        if (found !== undefined) return found;
      }
    }
    return undefined;
  }

  // ─── Download Button ───────────────────────────────────────────────

  downloadBtn.addEventListener('click', function () {
    if (!currentRunId) return;
    window.location.href = '/api/run/' + currentRunId + '/download';
  });

  // ─── Example Loading ──────────────────────────────────────────────

  var examplesGrid = document.getElementById('examples-grid');

  var EXAMPLE_META = {
    compliant: {
      icon: '✅',
      tagLabel: '508 Compliant',
      tagClass: 'example-tag-compliant',
      title: 'Compliant — Web Portal Modernization',
    },
    noncompliant: {
      icon: '❌',
      tagLabel: 'Non-Compliant',
      tagClass: 'example-tag-noncompliant',
      title: 'Non-Compliant — Intelligence Dashboard',
    },
    not_applicable: {
      icon: '⬜',
      tagLabel: 'Not Applicable',
      tagClass: 'example-tag-na',
      title: 'Not Applicable — Levee Construction',
    },
  };

  async function loadExamplesIndex() {
    try {
      var resp = await fetch('/api/examples');
      if (!resp.ok) return;
      var examples = await resp.json();
      if (!examples || examples.length === 0) {
        examplesGrid.innerHTML = '<p class="text-muted text-sm" style="grid-column:1/-1;text-align:center;">No pre-computed examples available.</p>';
        return;
      }
      renderExampleButtons(examples);
    } catch (e) {
      console.warn('Could not load examples:', e);
    }
  }

  function renderExampleButtons(examples) {
    examplesGrid.innerHTML = '';
    examples.forEach(function (ex) {
      var meta = EXAMPLE_META[ex.key] || { icon: '📄', tagLabel: ex.key, tagClass: 'example-tag-na', title: ex.label };

      var btn = document.createElement('button');
      btn.className = 'example-btn';
      btn.setAttribute('data-example-key', ex.key);
      btn.innerHTML =
        '<div class="example-btn-icon">' + meta.icon + '</div>' +
        '<div class="example-btn-label">' + escapeHtml(meta.title) + '</div>' +
        '<div class="example-btn-tag ' + meta.tagClass + '">' + meta.tagLabel + '</div>' +
        '<div class="example-btn-desc">' + escapeHtml(ex.description) + '</div>';

      btn.addEventListener('click', function () {
        loadExample(ex.key, btn);
      });
      examplesGrid.appendChild(btn);
    });
  }

  async function loadExample(key, btnElement) {
    // Visual feedback
    var allBtns = examplesGrid.querySelectorAll('.example-btn');
    allBtns.forEach(function (b) { b.classList.remove('active-example'); });
    btnElement.classList.add('loading', 'active-example');
    statusText.textContent = '⏳ Loading example…';

    try {
      var resp = await fetch('/api/examples/' + encodeURIComponent(key));
      if (!resp.ok) throw new Error('Failed to load example');
      var data = await resp.json();

      // Reset state
      pipelineView.innerHTML = '';
      summaryPanel.classList.remove('visible');
      summaryContent.innerHTML = '';
      downloadBtn.classList.remove('visible');
      Object.keys(documentTexts).forEach(function (k) { delete documentTexts[k]; });
      Object.keys(pipelineResults).forEach(function (k) { delete pipelineResults[k]; });

      // Show file in the file list
      if (data.results && data.results.files && data.results.files.length > 0) {
        var fileName = data.results.files[0].file_name;
        fileList.innerHTML = '';
        var li = document.createElement('li');
        li.className = 'file-item';
        li.innerHTML =
          '<span class="file-icon">' + (fileName.endsWith('.pdf') ? '📄' : '📝') + '</span>' +
          '<span class="file-name">' + escapeHtml(extractFileName(fileName)) + '</span>' +
          '<span class="file-size" style="color:var(--clr-primary);font-weight:600;">Example</span>';
        fileList.appendChild(li);
      }

      // Replay all SSE events through the existing rendering
      var events = data.events || [];
      var delay = 0;
      var STEP_DELAY = 80; // ms between events for a smooth visual cascade

      for (var i = 0; i < events.length; i++) {
        (function (evt, idx) {
          setTimeout(function () {
            handleStageEvent(evt);

            // On last event, show completion
            if (idx === events.length - 1) {
              statusText.textContent = '🎉 Example loaded — explore the pipeline stages below.';

              // Render the summary table
              if (data.results) {
                renderSummary(data.results);
              }
            }
          }, delay);
        })(events[i], i);
        delay += STEP_DELAY;
      }

      // If no events, show results directly
      if (events.length === 0 && data.results) {
        statusText.textContent = '📊 Example loaded.';
        renderSummary(data.results);
      }

    } catch (e) {
      statusText.textContent = '❌ Failed to load example: ' + e.message;
    } finally {
      btnElement.classList.remove('loading');
    }
  }

  // Load examples on startup
  loadExamplesIndex();

})();

