/* key copy — Minimalist light-mode client (inspired by oliviali.me) */

(() => {
  const state = {
    sheetB64: null,
    closeupB64: null,
    sampleId: null,
    blanks: {},
    analysis: null,
    customBitting: null,
    sheetImgEl: null,
    cornersPx: null,
    draggingCornerIdx: -1,
    bladeImgEl: null,
  };

  const $ = (id) => document.getElementById(id);
  const setStatus = (msg, isError = false) => {
    const el = $("statusToast");
    el.textContent = msg;
    el.style.color = isError ? "#b91c1c" : "#6b7280";
  };

  /* ==================== 1. LIGHT-MODE GALLERY WEBGL STL VIEWER ==================== */
  class STLWebGLViewer {
    constructor(canvas) {
      this.canvas = canvas;
      this.gl = canvas.getContext("webgl", { antialias: true, alpha: false });
      this.vertexCount = 0;
      this.wireCount = 0;
      this.wireframe = false;
      this.yaw = -0.48;
      this.pitch = 0.72;
      this.distance = 76.0;
      this.panX = 0.0;
      this.panY = 0.0;
      this.center = [26, 4, 1];
      this._initGL();
      this._bindEvents();
      this.render();
    }

    _initGL() {
      const gl = this.gl;
      if (!gl) return;

      const vsSrc = `
        attribute vec3 aPos;
        attribute vec3 aNorm;
        uniform mat4 uMVP;
        varying vec3 vNorm;
        varying vec3 vPos;
        void main() {
          vNorm = aNorm;
          vPos = aPos;
          gl_Position = uMVP * vec4(aPos, 1.0);
        }
      `;
      const fsSrc = `
        precision mediump float;
        varying vec3 vNorm;
        varying vec3 vPos;
        uniform int uMode; // 0 = warm satin brass, 1 = subtle light grid, 2 = ink wireframe
        uniform vec3 uEye;
        void main() {
          if (uMode == 1) {
            gl_FragColor = vec4(0.894, 0.902, 0.918, 1.0);
            return;
          }
          if (uMode == 2) {
            gl_FragColor = vec4(0.11, 0.098, 0.09, 1.0);
            return;
          }
          vec3 N = normalize(vNorm);
          vec3 V = normalize(uEye - vPos);
          vec3 L1 = normalize(vec3(0.42, -0.52, 0.88));
          vec3 L2 = normalize(vec3(-0.65, 0.48, 0.52));

          float d1 = max(dot(N, L1), 0.0);
          float d2 = max(dot(N, L2), 0.0) * 0.42;
          float hemi = 0.5 + 0.5 * N.z;

          vec3 H1 = normalize(L1 + V);
          float spec = pow(max(dot(N, H1), 0.0), 36.0) * 0.34;

          vec3 brass = vec3(0.79, 0.64, 0.33);
          vec3 ambient = mix(vec3(0.68, 0.55, 0.30), vec3(0.92, 0.82, 0.56), hemi) * 0.46;
          vec3 col = ambient + brass * (0.62 * d1 + d2) + vec3(1.0, 0.98, 0.92) * spec;
          gl_FragColor = vec4(col, 1.0);
        }
      `;

      const compile = (type, src) => {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        return s;
      };
      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
      gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
      gl.linkProgram(prog);
      gl.useProgram(prog);
      this.prog = prog;

      this.aPos = gl.getAttribLocation(prog, "aPos");
      this.aNorm = gl.getAttribLocation(prog, "aNorm");
      this.uMVP = gl.getUniformLocation(prog, "uMVP");
      this.uMode = gl.getUniformLocation(prog, "uMode");
      this.uEye = gl.getUniformLocation(prog, "uEye");

      this.posBuf = gl.createBuffer();
      this.normBuf = gl.createBuffer();
      this.wireBuf = gl.createBuffer();
      this.gridBuf = gl.createBuffer();
      this._buildGrid(0, 0);
    }

    _buildGrid(cx, cy) {
      const gl = this.gl;
      if (!gl) return;
      const lines = [];
      const half = 45;
      const step = 10;
      for (let i = -half; i <= half; i += step) {
        lines.push(cx - half, cy + i, -0.02, cx + half, cy + i, -0.02);
        lines.push(cx + i, cy - half, -0.02, cx + i, cy + half, -0.02);
      }
      this.gridVertexCount = lines.length / 3;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.gridBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lines), gl.STATIC_DRAW);
    }

    loadSTLBase64(b64) {
      const gl = this.gl;
      if (!gl) return;
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const dv = new DataView(bytes.buffer);
      const nTri = dv.getUint32(80, true);

      const pos = new Float32Array(nTri * 9);
      const norm = new Float32Array(nTri * 9);
      const wire = new Float32Array(nTri * 18);

      let minX = 1e9, minY = 1e9, minZ = 1e9;
      let maxX = -1e9, maxY = -1e9, maxZ = -1e9;

      let off = 84;
      for (let t = 0; t < nTri; t++) {
        const nx = dv.getFloat32(off, true);
        const ny = dv.getFloat32(off + 4, true);
        const nz = dv.getFloat32(off + 8, true);
        const pIdx = t * 9;
        for (let v = 0; v < 3; v++) {
          const vo = off + 12 + v * 12;
          const vx = dv.getFloat32(vo, true);
          const vy = dv.getFloat32(vo + 4, true);
          const vz = dv.getFloat32(vo + 8, true);
          pos[pIdx + v * 3] = vx;
          pos[pIdx + v * 3 + 1] = vy;
          pos[pIdx + v * 3 + 2] = vz;
          norm[pIdx + v * 3] = nx;
          norm[pIdx + v * 3 + 1] = ny;
          norm[pIdx + v * 3 + 2] = nz;

          if (vx < minX) minX = vx; if (vx > maxX) maxX = vx;
          if (vy < minY) minY = vy; if (vy > maxY) maxY = vy;
          if (vz < minZ) minZ = vz; if (vz > maxZ) maxZ = vz;
        }

        const wIdx = t * 18;
        wire[wIdx] = pos[pIdx]; wire[wIdx+1] = pos[pIdx+1]; wire[wIdx+2] = pos[pIdx+2];
        wire[wIdx+3] = pos[pIdx+3]; wire[wIdx+4] = pos[pIdx+4]; wire[wIdx+5] = pos[pIdx+5];
        wire[wIdx+6] = pos[pIdx+3]; wire[wIdx+7] = pos[pIdx+4]; wire[wIdx+8] = pos[pIdx+5];
        wire[wIdx+9] = pos[pIdx+6]; wire[wIdx+10] = pos[pIdx+7]; wire[wIdx+11] = pos[pIdx+8];
        wire[wIdx+12] = pos[pIdx+6]; wire[wIdx+13] = pos[pIdx+7]; wire[wIdx+14] = pos[pIdx+8];
        wire[wIdx+15] = pos[pIdx]; wire[wIdx+16] = pos[pIdx+1]; wire[wIdx+17] = pos[pIdx+2];

        off += 50;
      }

      this.center = [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5];
      this._buildGrid(this.center[0], this.center[1]);
      this.vertexCount = nTri * 3;
      this.wireCount = nTri * 6;

      gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.normBuf);
      gl.bufferData(gl.ARRAY_BUFFER, norm, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.wireBuf);
      gl.bufferData(gl.ARRAY_BUFFER, wire, gl.STATIC_DRAW);
      this.render();
    }

    setPreset(preset) {
      this.panX = 0;
      this.panY = 0;
      if (preset === "iso") { this.yaw = -0.48; this.pitch = 0.72; this.distance = 76; }
      else if (preset === "tip") { this.yaw = 1.52; this.pitch = 0.12; this.distance = 36; }
      this.render();
    }

    _bindEvents() {
      let dragging = false;
      let panMode = false;
      let lx = 0, ly = 0;

      this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
      this.canvas.addEventListener("mousedown", (e) => {
        dragging = true;
        panMode = e.button === 2 || e.shiftKey;
        lx = e.clientX;
        ly = e.clientY;
      });
      window.addEventListener("mouseup", () => { dragging = false; });
      window.addEventListener("mousemove", (e) => {
        if (!dragging) return;
        const dx = e.clientX - lx;
        const dy = e.clientY - ly;
        lx = e.clientX;
        ly = e.clientY;
        if (panMode) {
          this.panX -= dx * 0.06;
          this.panY += dy * 0.06;
        } else {
          this.yaw -= dx * 0.009;
          this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch + dy * 0.009));
        }
        this.render();
      });
      this.canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.distance = Math.max(14, Math.min(180, this.distance * (1 + e.deltaY * 0.001)));
        this.render();
      }, { passive: false });
      window.addEventListener("resize", () => this.render());
    }

    _matMul(a, b) {
      const out = new Float32Array(16);
      for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
          out[j * 4 + i] =
            a[0 * 4 + i] * b[j * 4 + 0] +
            a[1 * 4 + i] * b[j * 4 + 1] +
            a[2 * 4 + i] * b[j * 4 + 2] +
            a[3 * 4 + i] * b[j * 4 + 3];
        }
      }
      return out;
    }

    _perspective(fovRad, aspect, near, far) {
      const f = 1.0 / Math.tan(fovRad / 2);
      const nf = 1 / (near - far);
      return new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (far + near) * nf, -1,
        0, 0, 2 * far * near * nf, 0,
      ]);
    }

    _lookAt(eye, target, up) {
      let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
      let len = Math.hypot(zx, zy, zz) || 1;
      zx /= len; zy /= len; zz /= len;
      let xx = up[1] * zz - up[2] * zy;
      let xy = up[2] * zx - up[0] * zz;
      let xz = up[0] * zy - up[1] * zx;
      len = Math.hypot(xx, xy, xz) || 1;
      xx /= len; xy /= len; xz /= len;
      const yx = zy * xz - zz * xy;
      const yy = zz * xx - zx * xz;
      const yz = zx * xy - zy * xx;
      return new Float32Array([
        xx, yx, zx, 0,
        xy, yy, zy, 0,
        xz, yz, zz, 0,
        -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
        -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
        -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
        1,
      ]);
    }

    render() {
      const gl = this.gl;
      if (!gl) return;
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
      const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      // #f3f4f6 surface matching oliviali.me gray-100 containers
      gl.clearColor(0.953, 0.957, 0.965, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);

      const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
      const target = [this.center[0] + this.panX, this.center[1] + this.panY, this.center[2]];
      const eye = [
        target[0] + this.distance * cp * sy,
        target[1] - this.distance * cp * cy,
        target[2] + this.distance * sp,
      ];
      const up = Math.abs(this.pitch) > 1.5 ? [0, this.pitch > 0 ? 1 : -1, 0] : [0, 0, 1];
      const proj = this._perspective(0.66, w / h, 1.0, 400.0);
      const view = this._lookAt(eye, target, up);
      const mvp = this._matMul(proj, view);

      gl.useProgram(this.prog);
      gl.uniformMatrix4fv(this.uMVP, false, mvp);
      gl.uniform3fv(this.uEye, new Float32Array(eye));

      // Subtle architectural grid
      gl.uniform1i(this.uMode, 1);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.gridBuf);
      gl.enableVertexAttribArray(this.aPos);
      gl.vertexAttribPointer(this.aPos, 3, gl.FLOAT, false, 0, 0);
      gl.disableVertexAttribArray(this.aNorm);
      gl.drawArrays(gl.LINES, 0, this.gridVertexCount);

      if (this.vertexCount === 0) return;

      if (!this.wireframe) {
        gl.uniform1i(this.uMode, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
        gl.enableVertexAttribArray(this.aPos);
        gl.vertexAttribPointer(this.aPos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.normBuf);
        gl.enableVertexAttribArray(this.aNorm);
        gl.vertexAttribPointer(this.aNorm, 3, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.TRIANGLES, 0, this.vertexCount);
      } else {
        gl.uniform1i(this.uMode, 2);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.wireBuf);
        gl.enableVertexAttribArray(this.aPos);
        gl.vertexAttribPointer(this.aPos, 3, gl.FLOAT, false, 0, 0);
        gl.disableVertexAttribArray(this.aNorm);
        gl.drawArrays(gl.LINES, 0, this.wireCount);
      }
    }
  }

  const viewer = new STLWebGLViewer($("glCanvas"));

  /* ==================== 2. LIGHT-MODE BLADE ALIGNMENT OVERLAY ==================== */
  function renderBladeMetrology() {
    const canvas = $("bladeCanvas");
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const ch = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    canvas.width = cw;
    canvas.height = ch;

    ctx.fillStyle = "#f3f4f6";
    ctx.fillRect(0, 0, cw, ch);

    if (!state.analysis || !state.bladeImgEl) return;

    const bo = state.analysis.blade_overlay;
    const img = state.bladeImgEl;
    const pad = 32 * dpr;
    const scale = Math.min((cw - pad * 2) / img.width, (ch - pad * 2) / img.height);
    const ox = (cw - img.width * scale) * 0.5;
    const oy = (ch - img.height * scale) * 0.5;

    ctx.drawImage(img, ox, oy, img.width * scale, img.height * scale);

    const toX = (px) => ox + px * scale;
    const toY = (px) => oy + px * scale;
    const mmToPx = bo.px_per_mm;

    // Spine line
    ctx.strokeStyle = "#1c1917";
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    ctx.moveTo(toX(bo.shoulder_x_px - 16), toY(bo.spine_y_px));
    ctx.lineTo(toX(bo.tip_x_px + 14), toY(bo.spine_y_px));
    ctx.stroke();

    // Shoulder line
    ctx.beginPath();
    ctx.moveTo(toX(bo.shoulder_x_px), toY(bo.spine_y_px - 26));
    ctx.lineTo(toX(bo.shoulder_x_px), toY(bo.spine_y_px + 10.5 * mmToPx));
    ctx.stroke();

    // Measured edge (solid emerald)
    ctx.strokeStyle = "#059669";
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    bo.profile_x_mm.forEach((xm, idx) => {
      const ym = bo.remaining_height_mm[idx];
      const cx = toX(bo.shoulder_x_px + xm * mmToPx);
      const cy = toY(bo.spine_y_px + ym * mmToPx);
      if (idx === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.stroke();

    // Parametric snapped edge (dashed ink)
    ctx.strokeStyle = "#1c1917";
    ctx.lineWidth = 1.8 * dpr;
    ctx.setLineDash([5 * dpr, 4 * dpr]);
    ctx.beginPath();
    bo.parametric_x_mm.forEach((xm, idx) => {
      const ym = bo.parametric_y_mm[idx];
      const cx = toX(bo.shoulder_x_px + xm * mmToPx);
      const cy = toY(bo.spine_y_px + ym * mmToPx);
      if (idx === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // Clean editorial pin labels
    state.analysis.pin_cuts.forEach((pc) => {
      const px = toX(bo.shoulder_x_px + pc.x_mm * mmToPx);
      const pyActive = toY(bo.spine_y_px + pc.active_remaining_mm * mmToPx);

      ctx.strokeStyle = "rgba(28, 25, 23, 0.3)";
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.moveTo(px, toY(bo.spine_y_px));
      ctx.lineTo(px, pyActive + 18 * dpr);
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.fillRect(px - 15 * dpr, pyActive + 12 * dpr, 30 * dpr, 18 * dpr);
      ctx.strokeStyle = "#d1d5db";
      ctx.strokeRect(px - 15 * dpr, pyActive + 12 * dpr, 30 * dpr, 18 * dpr);

      ctx.fillStyle = "#1c1917";
      ctx.font = `600 ${10.5 * dpr}px ui-monospace, monospace`;
      ctx.textAlign = "center";
      ctx.fillText(`#${pc.active_code}`, px, pyActive + 25 * dpr);
      ctx.textAlign = "left";
    });
  }

  /* ==================== 3. LIGHT-MODE PAPER CORNERS CALIBRATION ==================== */
  function getPaperTransform(canvas, img) {
    const dpr = window.devicePixelRatio || 1;
    const pad = 24 * dpr;
    const scale = Math.min((canvas.width - pad * 2) / img.width, (canvas.height - pad * 2) / img.height);
    const ox = (canvas.width - img.width * scale) * 0.5;
    const oy = (canvas.height - img.height * scale) * 0.5;
    return { scale, ox, oy, dpr };
  }

  function renderPaperQuad() {
    const canvas = $("paperCanvas");
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    canvas.height = Math.max(1, Math.floor(canvas.clientHeight * dpr));

    ctx.fillStyle = "#f3f4f6";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    if (!state.sheetImgEl || !state.cornersPx) return;

    const img = state.sheetImgEl;
    const { scale, ox, oy } = getPaperTransform(canvas, img);
    ctx.drawImage(img, ox, oy, img.width * scale, img.height * scale);

    const origW = state.analysis?.sheet_preview?.orig_width_px || img.width;
    const origH = state.analysis?.sheet_preview?.orig_height_px || img.height;
    const sx = img.width / origW;
    const sy = img.height / origH;

    const pts = state.cornersPx.map(([x, y]) => [ox + x * sx * scale, oy + y * sy * scale]);

    ctx.strokeStyle = "#1c1917";
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath();
    pts.forEach(([px, py], i) => {
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.stroke();

    pts.forEach(([px, py]) => {
      ctx.fillStyle = "#1c1917";
      ctx.beginPath();
      ctx.arc(px, py, 5.5 * dpr, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2 * dpr;
      ctx.stroke();
    });

    if (state.draggingCornerIdx >= 0) {
      const [cxOrig, cyOrig] = state.cornersPx[state.draggingCornerIdx];
      const imgX = cxOrig * sx;
      const imgY = cyOrig * sy;
      const loupeR = 54 * dpr;
      const lx = canvas.width - loupeR - 20 * dpr;
      const ly = loupeR + 20 * dpr;

      ctx.save();
      ctx.beginPath();
      ctx.arc(lx, ly, loupeR, 0, Math.PI * 2);
      ctx.clip();
      const srcR = 20;
      ctx.drawImage(
        img,
        imgX - srcR, imgY - srcR, srcR * 2, srcR * 2,
        lx - loupeR, ly - loupeR, loupeR * 2, loupeR * 2
      );
      ctx.strokeStyle = "#1c1917";
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      ctx.moveTo(lx - loupeR, ly); ctx.lineTo(lx + loupeR, ly);
      ctx.moveTo(lx, ly - loupeR); ctx.lineTo(lx, ly + loupeR);
      ctx.stroke();
      ctx.restore();

      ctx.strokeStyle = "#1c1917";
      ctx.lineWidth = 2 * dpr;
      ctx.beginPath();
      ctx.arc(lx, ly, loupeR, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  function bindPaperEvents() {
    const canvas = $("paperCanvas");
    canvas.addEventListener("mousedown", (e) => {
      if (!state.sheetImgEl || !state.cornersPx) return;
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const mx = (e.clientX - rect.left) * dpr;
      const my = (e.clientY - rect.top) * dpr;

      const img = state.sheetImgEl;
      const { scale, ox, oy } = getPaperTransform(canvas, img);
      const origW = state.analysis?.sheet_preview?.orig_width_px || img.width;
      const origH = state.analysis?.sheet_preview?.orig_height_px || img.height;
      const sx = img.width / origW;
      const sy = img.height / origH;

      let bestIdx = -1;
      let bestDist = 18 * dpr;
      state.cornersPx.forEach(([x, y], idx) => {
        const dist = Math.hypot(mx - (ox + x * sx * scale), my - (oy + y * sy * scale));
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = idx;
        }
      });
      state.draggingCornerIdx = bestIdx;
      renderPaperQuad();
    });

    window.addEventListener("mousemove", (e) => {
      if (state.draggingCornerIdx < 0 || !state.sheetImgEl) return;
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const mx = (e.clientX - rect.left) * dpr;
      const my = (e.clientY - rect.top) * dpr;

      const img = state.sheetImgEl;
      const { scale, ox, oy } = getPaperTransform(canvas, img);
      const origW = state.analysis?.sheet_preview?.orig_width_px || img.width;
      const origH = state.analysis?.sheet_preview?.orig_height_px || img.height;
      const sx = img.width / origW;
      const sy = img.height / origH;

      const xOrig = Math.max(0, Math.min(origW - 1, (mx - ox) / (scale * sx)));
      const yOrig = Math.max(0, Math.min(origH - 1, (my - oy) / (scale * sy)));
      state.cornersPx[state.draggingCornerIdx] = [xOrig, yOrig];
      $("btnApplyCorners").disabled = false;
      renderPaperQuad();
    });

    window.addEventListener("mouseup", () => {
      if (state.draggingCornerIdx >= 0) {
        state.draggingCornerIdx = -1;
        renderPaperQuad();
      }
    });
  }
  bindPaperEvents();

  /* ==================== 4. VIEW SWITCHING & STATE ==================== */
  function switchTab(tabId) {
    document.querySelectorAll("#viewTabs .choice-link").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabId);
    });
    document.querySelectorAll(".canvas-panel").forEach((p) => {
      p.classList.toggle("active", p.id === tabId);
    });
    viewer.render();
    renderBladeMetrology();
    renderPaperQuad();
  }

  function populateBlankDropdown(activeCode, rankings) {
    const sel = $("blankSelect");
    sel.innerHTML = "";
    const confMap = {};
    (rankings || []).forEach((r) => { confMap[r.code] = Math.round(r.confidence * 100); });
    Object.values(state.blanks).forEach((spec) => {
      const opt = document.createElement("option");
      opt.value = spec.code;
      const pct = confMap[spec.code] ? ` (${confMap[spec.code]}%)` : "";
      opt.textContent = `${spec.name}${pct}`;
      if (spec.code === activeCode) opt.selected = true;
      sel.appendChild(opt);
    });
    sel.disabled = false;
  }

  function renderPinGrid(pinCuts, spec) {
    const grid = $("pinGrid");
    grid.innerHTML = "";
    pinCuts.forEach((pc, idx) => {
      const box = document.createElement("div");
      box.className = "pin-box";
      box.innerHTML = `
        <span class="pin-lbl">P${pc.pin}</span>
        <div class="pin-controls">
          <button type="button" class="pin-btn" data-idx="${idx}" data-delta="-1">&minus;</button>
          <span class="pin-num">${pc.active_code}</span>
          <button type="button" class="pin-btn" data-idx="${idx}" data-delta="1">+</button>
        </div>
      `;
      grid.appendChild(box);
    });

    grid.querySelectorAll(".pin-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = parseInt(btn.dataset.idx, 10);
        const delta = parseInt(btn.dataset.delta, 10);
        if (!state.customBitting) {
          state.customBitting = state.analysis.pin_cuts.map((p) => p.active_code);
        }
        state.customBitting[idx] = Math.max(
          spec.min_code,
          Math.min(spec.max_code, state.customBitting[idx] + delta)
        );
        $("btnResetBitting").disabled = false;
        regenerateSTLOnly();
      });
    });
  }

  function applyAnalysisToUI(data, isFullAnalysis = false) {
    state.analysis = data;
    const spec = data.blank_spec;
    const spacedCuts = data.active_bitting_code.split("").join(" ");

    $("detectedTitle").textContent = spec.name;
    $("detectedMeta").textContent = `Cuts ${spacedCuts} · ${data.mesh.bounds_mm.length_mm} mm`;

    populateBlankDropdown(data.active_blank_code, data.blank_rankings);
    renderPinGrid(data.pin_cuts, spec);

    viewer.loadSTLBase64(data.mesh.stl_b64);
    $("btnDownload").disabled = false;
    $("btnApplySTL").disabled = false;
    $("btnResetCorners").disabled = false;

    // Quiet technical summary tucked inside the bottom of Advanced disclosure
    const cal = data.calibration;
    const b = data.mesh.bounds_mm;
    $("techSummary").textContent =
      `Scale ${cal.effective_px_per_mm.toFixed(1)} px/mm · Blade ${data.measurements.blade_length_mm.toFixed(1)} × ${data.measurements.blade_height_mm.toFixed(1)} mm · ` +
      `Mesh ${b.length_mm} × ${b.height_mm} × ${b.thickness_mm} mm (${data.mesh.watertight ? "watertight" : "unverified"})`;

    const bImg = new Image();
    bImg.onload = () => {
      state.bladeImgEl = bImg;
      renderBladeMetrology();
    };
    bImg.src = data.blade_overlay.image_b64;

    if (isFullAnalysis) {
      state.cornersPx = cal.corners_px.map((pt) => [...pt]);
      if (data.sheet_preview?.image_b64) {
        const sImg = new Image();
        sImg.onload = () => {
          state.sheetImgEl = sImg;
          renderPaperQuad();
        };
        sImg.src = data.sheet_preview.image_b64;
      }
    }
  }

  function currentSTLOptionsPayload() {
    return {
      blank_code: $("blankSelect").disabled ? null : $("blankSelect").value,
      cut_mode: $("cutModeSelect").value,
      bow_mode: $("bowModeSelect").value,
      custom_bitting: state.customBitting,
      include_grooves: $("chkGrooves").checked,
      xy_offset_mm: parseFloat($("sliderKerf").value),
      thickness_offset_mm: parseFloat($("sliderThick").value),
      bow_label: $("inputBowLabel").value.trim(),
    };
  }

  async function runFullAnalysis(customCorners = null, overrideBlank = null) {
    if (!state.sampleId && !state.sheetB64) return;
    setStatus("Generating 3D model...");
    try {
      const res = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sheet_image_b64: state.sampleId ? null : state.sheetB64,
          closeup_image_b64: state.sampleId ? null : state.closeupB64,
          sample_id: state.sampleId,
          custom_corners: customCorners,
          paper_size: $("paperSizeSelect").value,
          override_blank_code: overrideBlank,
          stl_options: currentSTLOptionsPayload(),
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Analysis failed");
      applyAnalysisToUI(data, true);
      setStatus("");
    } catch (err) {
      setStatus(err.message, true);
    }
  }

  async function regenerateSTLOnly() {
    if (!state.analysis) return;
    setStatus("Updating...");
    try {
      const res = await fetch("/api/regenerate-stl", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(currentSTLOptionsPayload()),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Update failed");
      data.sheet_preview = state.analysis.sheet_preview;
      applyAnalysisToUI(data, false);
      setStatus("");
    } catch (err) {
      setStatus(err.message, true);
    }
  }

  /* ==================== 5. EVENTS ==================== */
  function setupDropzone(dropEl, inputEl, thumbEl, placeholderEl, onLoaded) {
    const handleFile = (file) => {
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        thumbEl.src = ev.target.result;
        thumbEl.classList.remove("hidden");
        placeholderEl.classList.add("hidden");
        state.sampleId = null;
        $("runRow").classList.remove("hidden");
        onLoaded(ev.target.result);
      };
      reader.readAsDataURL(file);
    };

    inputEl.addEventListener("change", (e) => handleFile(e.target.files[0]));
    dropEl.addEventListener("dragover", (e) => { e.preventDefault(); dropEl.classList.add("dragover"); });
    dropEl.addEventListener("dragleave", () => dropEl.classList.remove("dragover"));
    dropEl.addEventListener("drop", (e) => {
      e.preventDefault();
      dropEl.classList.remove("dragover");
      if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
    });
  }

  setupDropzone($("dropSheet"), $("inputSheet"), $("thumbSheet"), $("placeholderSheet"), (b64) => {
    state.sheetB64 = b64;
    state.customBitting = null;
    runFullAnalysis();
  });

  setupDropzone($("dropCloseup"), $("inputCloseup"), $("thumbCloseup"), $("placeholderCloseup"), (b64) => {
    state.closeupB64 = b64;
    state.customBitting = null;
    if (state.sheetB64) runFullAnalysis();
    else setStatus("Now add the 8.5 × 11\" sheet photo.");
  });

  $("btnLoadSample").addEventListener("click", async () => {
    setStatus("Loading sample...");
    try {
      const res = await fetch("/api/sample-images/paper_sc1");
      const imgs = await res.json();
      if (!res.ok) throw new Error(imgs.detail || "Sample unavailable");
      state.sampleId = "paper_sc1";
      state.customBitting = null;
      $("thumbSheet").src = imgs.sheet_b64;
      $("thumbSheet").classList.remove("hidden");
      $("placeholderSheet").classList.add("hidden");
      if (imgs.closeup_b64) {
        $("thumbCloseup").src = imgs.closeup_b64;
        $("thumbCloseup").classList.remove("hidden");
        $("placeholderCloseup").classList.add("hidden");
      }
      await runFullAnalysis();
    } catch (err) {
      setStatus(err.message, true);
    }
  });

  $("btnAnalyze").addEventListener("click", () => runFullAnalysis());
  $("btnDownload").addEventListener("click", () => {
    window.location.href = "/api/download.stl";
  });

  $("blankSelect").addEventListener("change", () => {
    state.customBitting = null;
    $("btnResetBitting").disabled = true;
    regenerateSTLOnly();
  });

  $("btnResetBitting").addEventListener("click", () => {
    state.customBitting = null;
    $("btnResetBitting").disabled = true;
    regenerateSTLOnly();
  });

  $("paperSizeSelect").addEventListener("change", () => runFullAnalysis());
  $("cutModeSelect").addEventListener("change", () => regenerateSTLOnly());
  $("bowModeSelect").addEventListener("change", () => regenerateSTLOnly());
  $("chkGrooves").addEventListener("change", () => regenerateSTLOnly());

  $("sliderKerf").addEventListener("input", (e) => {
    $("lblKerf").textContent = `${parseFloat(e.target.value).toFixed(2)} mm`;
  });
  $("sliderKerf").addEventListener("change", () => regenerateSTLOnly());

  $("sliderThick").addEventListener("input", (e) => {
    $("lblThick").textContent = `${parseFloat(e.target.value).toFixed(2)} mm`;
  });
  $("sliderThick").addEventListener("change", () => regenerateSTLOnly());

  $("btnApplySTL").addEventListener("click", () => regenerateSTLOnly());
  $("inputBowLabel").addEventListener("keydown", (e) => {
    if (e.key === "Enter") regenerateSTLOnly();
  });

  document.querySelectorAll("#viewTabs .choice-link").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.querySelectorAll("[data-back3d]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab("tab3d"));
  });

  document.querySelectorAll("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => viewer.setPreset(btn.dataset.cam));
  });
  $("btnWireframe").addEventListener("click", (e) => {
    viewer.wireframe = !viewer.wireframe;
    e.currentTarget.textContent = viewer.wireframe ? "Solid" : "Wireframe";
    viewer.render();
  });

  $("btnApplyCorners").addEventListener("click", () => {
    $("btnApplyCorners").disabled = true;
    runFullAnalysis(state.cornersPx, $("blankSelect").value);
  });
  $("btnResetCorners").addEventListener("click", () => {
    $("btnApplyCorners").disabled = true;
    runFullAnalysis(null, $("blankSelect").value);
  });

  window.addEventListener("resize", () => {
    renderBladeMetrology();
    renderPaperQuad();
  });

  (async function init() {
    try {
      const bRes = await fetch("/api/blanks");
      const bData = await bRes.json();
      state.blanks = bData.blanks || {};

      const sRes = await fetch("/api/samples");
      const sData = await sRes.json();
      if ((sData.samples || []).some((s) => s.id === "paper_sc1")) {
        $("btnLoadSample").click();
      }
    } catch (_) {}
  })();
})();
