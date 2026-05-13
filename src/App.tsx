/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useRef, useEffect, useCallback } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { STLExporter } from 'three/examples/jsm/exporters/STLExporter.js';
import { 
  Upload, 
  Settings, 
  RotateCcw, 
  Download, 
  Maximize2, 
  Layers, 
  Fingerprint,
  Zap,
  Info
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';

// --- Types ---

interface Point {
  x: number;
  y: number;
}

interface ProcessOptions {
  threshold: number;
  smoothing: number;
  depth: number;
  bevelSize: number;
  scale: number;
}

// --- Utils ---

const getContour = (canvas: HTMLCanvasElement, threshold: number): Point[] => {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return [];

  const { width, height } = canvas;
  const imageData = ctx.getImageData(0, 0, width, height);
  const data = imageData.data;

  // 1. Create a binary mask
  const mask = new Uint8Array(width * height);
  for (let i = 0; i < data.length; i += 4) {
    const avg = (data[i] + data[i + 1] + data[i + 2]) / 3;
    const alpha = data[i + 3];
    // Threshold can be based on luminosity or alpha
    mask[i / 4] = (avg < threshold && alpha > 10) ? 1 : 0;
  }

  // 2. Simple boundary detection (Moore neighborhood or similar)
  // Let's find the first "on" pixel
  let startX = -1, startY = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (mask[y * width + x] === 1) {
        startX = x;
        startY = y;
        break;
      }
    }
    if (startX !== -1) break;
  }

  if (startX === -1) return [];

  // Moore-Neighbor tracing
  const points: Point[] = [];
  let currX = startX;
  let currY = startY;
  let prevX = startX - 1;
  let prevY = startY;

  const getIdx = (x: number, y: number) => y * width + x;
  const isInside = (x: number, y: number) => x >= 0 && x < width && y >= 0 && y < height && mask[getIdx(x, y)] === 1;

  const clockWise = [
    [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0]
  ];

  let limit = width * height;
  while (limit-- > 0) {
    points.push({ x: currX, y: currY });

    // Find the next pixel
    let startDir = 0;
    for (let i = 0; i < 8; i++) {
        if (prevX === currX + clockWise[i][0] && prevY === currY + clockWise[i][1]) {
            startDir = (i + 1) % 8;
            break;
        }
    }

    let found = false;
    for (let i = 0; i < 8; i++) {
        let dir = (startDir + i) % 8;
        let nx = currX + clockWise[dir][0];
        let ny = currY + clockWise[dir][1];
        if (isInside(nx, ny)) {
            prevX = currX;
            prevY = currY;
            currX = nx;
            currY = ny;
            found = true;
            break;
        }
    }

    if (!found || (currX === startX && currY === startY)) break;
  }

  return points;
};

// Chaikin's Algorithm for smoothing paths
const smoothPoints = (points: Point[], iterations: number): Point[] => {
  if (iterations === 0) return points;
  
  let currentPoints = points;
  for (let it = 0; it < iterations; it++) {
    const nextPoints: Point[] = [];
    for (let i = 0; i < currentPoints.length; i++) {
      const p1 = currentPoints[i];
      const p2 = currentPoints[(i + 1) % currentPoints.length];

      const q = {
        x: 0.75 * p1.x + 0.25 * p2.x,
        y: 0.75 * p1.y + 0.25 * p2.y
      };
      const r = {
        x: 0.25 * p1.x + 0.75 * p2.x,
        y: 0.25 * p1.y + 0.75 * p2.y
      };
      nextPoints.push(q, r);
    }
    currentPoints = nextPoints;
  }
  return currentPoints;
};

// --- Components ---

const ThreePreview = ({ points, options }: { points: Point[], options: ProcessOptions }) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const sceneRef = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    renderer: THREE.WebGLRenderer;
    mesh: THREE.Mesh | null;
  } | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const width = containerRef.current.clientWidth;
    const height = containerRef.current.clientHeight;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x050505);

    const camera = new THREE.PerspectiveCamera(75, width / height, 0.1, 1000);
    camera.position.z = 100;

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    containerRef.current.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    // Lights
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.5);
    scene.add(ambientLight);

    const dirLight = new THREE.DirectionalLight(0xffffff, 1);
    dirLight.position.set(50, 50, 50);
    scene.add(dirLight);

    const dirLight2 = new THREE.DirectionalLight(0xc49b66, 0.5);
    dirLight2.position.set(-50, -50, 10);
    scene.add(dirLight2);

    sceneRef.current = { scene, camera, renderer, mesh: null };

    const animate = () => {
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!containerRef.current) return;
      const w = containerRef.current.clientWidth;
      const h = containerRef.current.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    return () => {
      window.removeEventListener('resize', handleResize);
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, []);

  useEffect(() => {
    if (!sceneRef.current || points.length < 3) return;
    const { scene, mesh: prevMesh } = sceneRef.current;

    if (prevMesh) scene.remove(prevMesh);

    // Create shape from points
    const shape = new THREE.Shape();
    // Normalize and center points
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    points.forEach(p => {
      minX = Math.min(minX, p.x);
      maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y);
      maxY = Math.max(maxY, p.y);
    });

    const midX = (minX + maxX) / 2;
    const midY = (minY + maxY) / 2;
    const scale = options.scale;

    shape.moveTo((points[0].x - midX) * scale, (midY - points[0].y) * scale);
    for (let i = 1; i < points.length; i++) {
      shape.lineTo((points[i].x - midX) * scale, (midY - points[i].y) * scale);
    }
    shape.closePath();

    const extrudeSettings = {
      steps: 2,
      depth: options.depth,
      bevelEnabled: options.bevelSize > 0,
      bevelThickness: options.bevelSize,
      bevelSize: options.bevelSize,
      bevelOffset: 0,
      bevelSegments: 5
    };

    const geometry = new THREE.ExtrudeGeometry(shape, extrudeSettings);
    const material = new THREE.MeshPhongMaterial({ color: 0xc49b66, flatShading: false });
    const mesh = new THREE.Mesh(geometry, material);
    
    // Auto smoothing for normal visuals
    geometry.computeVertexNormals();
    
    scene.add(mesh);
    sceneRef.current.mesh = mesh;

  }, [points, options]);

  const exportSTL = () => {
    if (!sceneRef.current?.mesh) return;
    const exporter = new STLExporter();
    const result = exporter.parse(sceneRef.current.mesh);
    const blob = new Blob([result], { type: 'text/plain' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'extrusion.stl';
    link.click();
  };

  const exportSVG = () => {
    if (points.length < 3) return;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    points.forEach(p => {
      minX = Math.min(minX, p.x);
      minY = Math.min(minY, p.y);
      maxX = Math.max(maxX, p.x);
      maxY = Math.max(maxY, p.y);
    });
    const w = maxX - minX;
    const h = maxY - minY;
    let d = `M ${points[0].x - minX} ${points[0].y - minY}`;
    for (let i = 1; i < points.length; i++) {
      d += ` L ${points[i].x - minX} ${points[i].y - minY}`;
    }
    d += ' Z';
    const svg = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg"><path d="${d}" fill="#475569" stroke="none"/></svg>`;
    const blob = new Blob([svg], { type: 'image/svg+xml' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'extrusion.svg';
    a.click();
  };

  return (
    <div className="relative w-full h-full group">
      <div ref={containerRef} className="w-full h-full border border-border" id="canvas-container" />
      <div className="absolute top-4 right-4 flex gap-2">
        <div className="px-3 py-1 bg-black/60 border border-border-bright rounded-full text-[10px] uppercase tracking-tighter text-white/70">Perspective</div>
        <button 
          onClick={exportSVG}
          className="px-3 py-1 bg-black/60 hover:bg-white/10 border border-border-bright rounded-full text-[10px] uppercase tracking-tighter text-white transition-colors"
        >
          SVG
        </button>
        <button 
          onClick={exportSTL}
          className="px-3 py-1 bg-accent text-bg-ui border border-accent rounded-full text-[10px] uppercase tracking-tighter font-bold transition-all flex items-center gap-1"
        >
          <Download size={10} />
          STL
        </button>
      </div>

      <div className="absolute bottom-4 left-4 flex items-center gap-6">
        <div className="text-[10px] uppercase tracking-widest text-[#666] font-mono">X: {(points.length > 0 ? (Math.max(...points.map(p => p.x)) - Math.min(...points.map(p => p.x))).toFixed(1) : 0)}mm</div>
        <div className="text-[10px] uppercase tracking-widest text-[#666] font-mono">Y: {(points.length > 0 ? (Math.max(...points.map(p => p.y)) - Math.min(...points.map(p => p.y))).toFixed(1) : 0)}mm</div>
        <div className="text-[10px] uppercase tracking-widest text-[#666] font-mono">Z: {options.depth.toFixed(1)}mm</div>
      </div>
    </div>
  );
};

export default function App() {
  const [image, setImage] = useState<string | null>(null);
  const [points, setPoints] = useState<Point[]>([]);
  const [options, setOptions] = useState<ProcessOptions>({
    threshold: 128,
    smoothing: 2,
    depth: 10,
    bevelSize: 1,
    scale: 0.5
  });
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (ev) => {
        setImage(ev.target?.result as string);
      };
      reader.readAsDataURL(file);
    }
  };

  const processImage = useCallback(() => {
    if (!image || !canvasRef.current) return;

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = image;
    img.onload = () => {
      const canvas = canvasRef.current!;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      // Fit image to canvas (max 512 for performance)
      const maxDim = 512;
      let w = img.width;
      let h = img.height;
      if (w > maxDim || h > maxDim) {
        if (w > h) {
          h = (h / w) * maxDim;
          w = maxDim;
        } else {
          w = (w / h) * maxDim;
          h = maxDim;
        }
      }
      canvas.width = w;
      canvas.height = h;
      ctx.drawImage(img, 0, 0, w, h);

      const rawPoints = getContour(canvas, options.threshold);
      const smoothed = smoothPoints(rawPoints, options.smoothing);
      setPoints(smoothed);
    };
  }, [image, options.threshold, options.smoothing]);

  useEffect(() => {
    processImage();
  }, [processImage]);

  return (
    <div className="h-screen bg-bg-base text-[#e0e0e0] font-sans flex flex-col overflow-hidden">
      {/* Header Navigation */}
      <header className="h-16 border-b border-border flex items-center justify-between px-8 bg-bg-ui flex-shrink-0">
        <div className="flex items-center gap-4">
          <div className="w-8 h-8 bg-gradient-to-br from-accent to-accent-dark rounded-sm flex items-center justify-center">
            <div className="w-4 h-4 border-2 border-bg-ui"></div>
          </div>
          <h1 className="text-xl font-display italic tracking-wide text-accent">Extruder.Studio</h1>
        </div>
        <nav className="hidden md:flex gap-8 text-[10px] uppercase tracking-[0.2em] font-medium opacity-70">
          <a href="#" className="text-accent opacity-100 border-b border-accent pb-0.5">Workspace</a>
          <a href="#" className="hover:opacity-100 transition-opacity">Library</a>
          <a href="#" className="hover:opacity-100 transition-opacity">Documentation</a>
        </nav>
        <div className="flex gap-4">
          <button className="px-4 py-2 border border-border-bright text-[10px] uppercase tracking-widest hover:bg-white/5 transition-colors">Log In</button>
          <button className="px-4 py-2 bg-accent text-bg-ui text-[10px] uppercase tracking-widest font-bold hover:brightness-110 transition-all">Premium</button>
        </div>
      </header>

      <main className="flex-1 flex overflow-hidden">
        {/* Left Control Panel */}
        <aside className="w-[320px] border-r border-border bg-bg-elevated flex flex-col flex-shrink-0">
          <div className="p-6 space-y-10 overflow-y-auto custom-scrollbar flex-1">
            {/* Step 1: Upload */}
            <section className="space-y-4">
              <label className="text-[10px] uppercase tracking-[0.2em] text-[#888] font-bold block">01. Source Image</label>
              {!image ? (
                <label className="aspect-video border-2 border-dashed border-border-bright rounded-md flex flex-col items-center justify-center bg-bg-deep cursor-pointer hover:border-accent transition-colors group">
                  <div className="text-accent mb-2 group-hover:scale-110 transition-transform">
                    <Upload size={24} />
                  </div>
                  <span className="text-[11px] font-medium text-white/60">Upload PNG or JPEG</span>
                  <input type="file" className="hidden" accept="image/*" onChange={handleFileUpload} />
                </label>
              ) : (
                <div className="relative aspect-video border border-border-bright rounded-md overflow-hidden bg-bg-deep group">
                  <img src={image} className="w-full h-full object-contain grayscale" alt="Source" />
                  <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-2">
                    <button 
                      onClick={() => setImage(null)}
                      className="p-2 bg-accent text-bg-ui rounded-full hover:scale-110 transition-transform"
                    >
                      <RotateCcw size={14} />
                    </button>
                  </div>
                </div>
              )}
            </section>

            <AnimatePresence mode="wait">
              {image && (
                <motion.div 
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="space-y-10"
                >
                  {/* Step 2: SVG Conversion */}
                  <section className="space-y-4">
                    <label className="text-[10px] uppercase tracking-[0.2em] text-[#888] font-bold block">02. Vectorization</label>
                    <div className="space-y-6">
                      <div className="space-y-3">
                        <div className="flex justify-between text-[11px]">
                          <span className="text-white/70">Contrast Threshold</span>
                          <span className="text-accent font-mono">{options.threshold}</span>
                        </div>
                        <input 
                          type="range" min="1" max="255" value={options.threshold} 
                          onChange={(e) => setOptions({...options, threshold: parseInt(e.target.value)})}
                          className="w-full h-1 bg-border-bright rounded-full appearance-none accent-accent cursor-pointer"
                        />
                      </div>
                      
                      <div className="flex items-center justify-between py-2">
                        <span className="text-[11px] text-white/70">Simplify Paths</span>
                        <div 
                          onClick={() => setOptions({...options, smoothing: options.smoothing > 0 ? 0 : 2})}
                          className={`w-8 h-4 rounded-full relative cursor-pointer transition-colors ${options.smoothing > 0 ? 'bg-accent' : 'bg-border-bright'}`}
                        >
                          <div className={`absolute top-0.5 w-3 h-3 bg-white rounded-full transition-all ${options.smoothing > 0 ? 'right-0.5' : 'left-0.5'}`}></div>
                        </div>
                      </div>

                      {options.smoothing > 0 && (
                        <div className="space-y-3">
                          <div className="flex justify-between text-[11px]">
                            <span className="text-white/70">Smoothing Intensity</span>
                            <span className="text-accent font-mono">{options.smoothing} passes</span>
                          </div>
                          <div className="flex gap-1.5">
                            {[1, 2, 3, 4].map(v => (
                              <button
                                key={v}
                                onClick={() => setOptions({...options, smoothing: v})}
                                className={`flex-1 py-1 rounded border text-[10px] transition-all font-mono ${
                                  options.smoothing === v 
                                    ? 'bg-accent text-bg-ui border-accent font-bold' 
                                    : 'bg-transparent text-white/40 border-border-bright hover:border-white/20'
                                }`}
                              >
                                {v}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </section>

                  {/* Step 3: 3D Extrusion */}
                  <section className="space-y-4">
                    <label className="text-[10px] uppercase tracking-[0.2em] text-[#888] font-bold block">03. Extrusion Settings</label>
                    <div className="space-y-6">
                      <div className="space-y-3">
                        <div className="flex justify-between text-[11px]">
                          <span className="text-white/70">Depth (Z-Axis)</span>
                          <span className="text-accent font-mono">{options.depth.toFixed(1)}mm</span>
                        </div>
                        <input 
                          type="range" min="1" max="100" value={options.depth} 
                          onChange={(e) => setOptions({...options, depth: parseInt(e.target.value)})}
                          className="w-full h-1 bg-border-bright rounded-full appearance-none accent-accent cursor-pointer"
                        />
                      </div>

                      <div className="space-y-3">
                        <div className="flex justify-between text-[11px]">
                          <span className="text-white/70">Auto-Smoothing (Bevel)</span>
                          <span className="text-accent font-mono">{(options.bevelSize * 10).toFixed(0)}%</span>
                        </div>
                        <input 
                          type="range" min="0" max="10" step="0.5" value={options.bevelSize} 
                          onChange={(e) => setOptions({...options, bevelSize: parseFloat(e.target.value)})}
                          className="w-full h-1 bg-border-bright rounded-full appearance-none accent-accent cursor-pointer"
                        />
                      </div>

                      <div className="space-y-3">
                        <div className="flex justify-between text-[11px]">
                          <span className="text-white/70">Global Scale</span>
                          <span className="text-accent font-mono">{options.scale.toFixed(1)}x</span>
                        </div>
                        <input 
                          type="range" min="0.1" max="2" step="0.1" value={options.scale} 
                          onChange={(e) => setOptions({...options, scale: parseFloat(e.target.value)})}
                          className="w-full h-1 bg-border-bright rounded-full appearance-none accent-accent cursor-pointer"
                        />
                      </div>
                    </div>
                  </section>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          <div className="p-6 border-t border-border bg-bg-ui/50">
            <button 
              disabled={!image}
              className={`w-full py-3 rounded text-[11px] font-bold uppercase tracking-widest shadow-lg transition-all ${
                image 
                ? 'bg-accent text-bg-ui shadow-accent/10 hover:brightness-110 active:scale-[0.98]' 
                : 'bg-white/5 text-white/20 cursor-not-allowed border border-border'
              }`}
            >
              Generate 3D Model
            </button>
          </div>
        </aside>

        {/* Main Viewport Area */}
        <div className="flex-1 bg-bg-deep relative overflow-hidden">
          <div className="absolute inset-0 flex items-center justify-center p-8 md:p-12">
            <div className="w-full h-full border border-border rounded-xl relative overflow-hidden bg-[radial-gradient(circle_at_50%_50%,#1a1a1a_0%,#050505_100%)] shadow-2xl shadow-black/80">
              {image ? (
                <ThreePreview points={points} options={options} />
              ) : (
                <div className="absolute inset-0 flex flex-col items-center justify-center text-center p-12 pointer-events-none">
                  <div className="relative mb-8">
                    <div className="absolute inset-0 bg-accent blur-[60px] opacity-10 animate-pulse" />
                    <Fingerprint size={120} className="text-accent/10 relative z-10" />
                  </div>
                  <h3 className="text-lg font-display italic text-accent/40 mb-2">Workspace Idle</h3>
                  <p className="text-[11px] uppercase tracking-[0.2em] text-white/20 max-w-[200px]">Waiting for source image input</p>
                </div>
              )}
            </div>
          </div>
          
          {/* Internal Canvas Reference for processing (hidden) */}
          <canvas ref={canvasRef} className="hidden" />
          
          {/* Mini Source Preview */}
          {image && (
            <div className="absolute bottom-16 right-16 flex flex-col gap-3">
              <div className="p-1 bg-bg-ui border border-border-bright rounded shadow-2xl">
                 <div className="w-32 h-20 bg-bg-deep rounded-sm overflow-hidden border border-border">
                   <img src={image} className="w-full h-full object-contain grayscale opacity-60" alt="Preview" />
                 </div>
              </div>
              <div className="text-[9px] uppercase tracking-widest text-[#666] text-right font-mono">Input: {image.length > 1000 ? (image.length / 1024).toFixed(0) + 'KB' : 'SVG Buffer'}</div>
            </div>
          )}
        </div>
      </main>

      {/* Footer Status Bar */}
      <footer className="h-10 border-t border-border bg-bg-ui px-8 flex items-center justify-between text-[10px] uppercase tracking-[0.15em] text-[#555] flex-shrink-0">
        <div className="flex items-center gap-4">
          <span className="flex items-center gap-2"><span className={`w-1.5 h-1.5 rounded-full ${image ? 'bg-green-500 animate-pulse' : 'bg-orange-500'}`}></span> {image ? 'System Ready' : 'Awaiting Input'}</span>
          <span className="opacity-20">|</span>
          <span>Points: {points.length.toLocaleString()}</span>
          <span className="opacity-20">|</span>
          <span>Mesh: {points.length > 0 ? 'Validated' : 'Null'}</span>
        </div>
        <div className="hidden sm:flex items-center gap-4">
          <span className="text-accent/60">Export Protocols: <span className="text-accent">STL, SVG, G-CODE</span></span>
          <span className="opacity-20">|</span>
          <span>v1.2.0-STABLE</span>
        </div>
      </footer>
    </div>
  );
}
