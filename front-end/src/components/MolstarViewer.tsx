/**
 * MolstarViewer.tsx — Production-grade Mol* 3D Molecular Viewer
 *
 * Implements:
 *  - Cinematic scientific visualization: atomistic protein-DNA complex against pure black background
 *  - Custom chain coloring:
 *      * Protein chains: Cyan (#00d4ff), Electric Blue (#4488ff), Violet (#9966ff), Magenta (#ff44cc)
 *      * DNA strands: Orange (#ff8800), Warm Gold (#ffcc00), Amber (#ffaa00)
 *  - Independent per-chain components with working show/hide toggle
 *  - Mutation site highlighting with vivid red/pink sphere overlay (#ff2244)
 *  - Interface interaction highlight for computed contacts and H-bonds
 *  - Multiple representations: cartoon, ball-and-stick, sticks, lines, surface, spacefill
 *  - Camera controls: reset view, focus residue, trackball rotate/pan/zoom
 *  - Click-to-inspect residues and nucleotides
 */

import { useEffect, useRef, useCallback, forwardRef, useImperativeHandle } from 'react';
import type { ViewerSettings, ChainInfo } from '../types/api';

import { renderReact18 } from 'molstar/lib/mol-plugin-ui/react18';
import { createPluginUI } from 'molstar/lib/mol-plugin-ui';
import { DefaultPluginUISpec } from 'molstar/lib/mol-plugin-ui/spec';
import type { PluginUIContext } from 'molstar/lib/mol-plugin-ui/context';
import { PluginCommands } from 'molstar/lib/mol-plugin/commands';
import { Color } from 'molstar/lib/mol-util/color';
import { StateObjectRef } from 'molstar/lib/mol-state';
import type { PluginStateObject as PSO } from 'molstar/lib/mol-plugin-state/objects';

import 'molstar/build/viewer/molstar.css';
import 'molstar/lib/mol-plugin-ui/skin/dark.scss';

// ── Scientific colour palette (Strict Zero Blue) ──────────────────────────
const PROTEIN_PALETTE = [
  Color(0xd7ff3f), // Electric Lime
  Color(0xe2e8f0), // Platinum Silver
  Color(0x4ade80), // Spring Green
  Color(0x94a3b8), // Metallic Slate
  Color(0x84cc16), // Chartreuse
];

const DNA_PALETTE = [
  Color(0xffb800), // Amber Gold
  Color(0xff9900), // Warm Orange
  Color(0xffcc00), // Bright Yellow
  Color(0xe67300), // Deep Amber
];

const MUTATION_COLOR = Color(0xff3b30); // High-visibility Crimson
const INTERFACE_COLOR = Color(0xd7ff3f); // Electric Lime
const BG_COLOR = Color(0x000000);

function applyCanvasStyling(plugin: PluginUIContext) {
  if (!plugin.canvas3d) return;
  plugin.canvas3d.setProps((props) => {
    props.transparentBackground = false;
    props.renderer.backgroundColor = BG_COLOR;
    props.renderer.ambientIntensity = 1.0;
  });
}

export interface MolstarViewerHandle {
  loadPdb(pdbText: string, id: string, chains?: ChainInfo[]): Promise<void>;
  resetCamera(): void;
  orientAxes(): void;
  takeScreenshot(filename?: string): Promise<void>;
  focusResidue(chain: string, resseq: number): void;
  setRepresentation(rep: ViewerSettings['representation']): void;
  setChainVisibility(chainId: string, visible: boolean): void;
  highlightMutation(chain: string, resseq: number, show: boolean): void;
  toggleInterfaceHighlight(show: boolean): void;
  toggleSpin(spin: boolean): void;
}

interface Props {
  settings: ViewerSettings;
  onSelectionChange?: (info: { chain: string; resseq: number; resname: string } | null) => void;
}

const MolstarViewer = forwardRef<MolstarViewerHandle, Props>(({ onSelectionChange }, ref) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const pluginRef = useRef<PluginUIContext | null>(null);
  const initRef = useRef<Promise<PluginUIContext> | null>(null);

  // References to structure and per-chain component cells
  const structureRef = useRef<StateObjectRef<PSO.Molecule.Structure> | null>(null);
  const chainComponentRefs = useRef<Map<string, string>>(new Map());
  const chainColorMap = useRef<Map<string, Color>>(new Map());
  const mutationHighlightRef = useRef<string | null>(null);
  const interfaceHighlightRef = useRef<string | null>(null);

  // ── Initialize Mol* ─────────────────────────────────────────────────────
  useEffect(() => {
    if (!containerRef.current || initRef.current) return;

    const spec = DefaultPluginUISpec();
    spec.layout = {
      initial: {
        isExpanded: false,
        showControls: false,
        regionState: {
          bottom: 'hidden',
          left: 'hidden',
          right: 'hidden',
          top: 'hidden',
        },
      },
    };

    initRef.current = createPluginUI({
      target: containerRef.current,
      render: renderReact18,
      spec,
    }).then(async (plugin) => {
      pluginRef.current = plugin;

      // Pure black canvas styling with enhanced 3D lighting
      try {
        await plugin.canvas3dInitialized;
        applyCanvasStyling(plugin);
      } catch (err) {
        console.warn('Canvas3D init:', err);
      }

      if (onSelectionChange) {
        plugin.behaviors.interaction.click.subscribe((e) => {
          try {
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            const loci = (e.current as any)?.loci;
            if (!loci || loci.kind === 'empty-loci') {
              onSelectionChange(null);
              return;
            }
            if (loci.kind === 'structure-element-loci' && loci.elements?.length > 0) {
              const el = loci.elements[0];
              const unit = el.unit;
              const atomIdx = unit.elements[el.indices[0]];
              const hier = unit.model.atomicHierarchy;
              const residueIdx = hier.residueAtomSegments.index[atomIdx];
              const chainIdx = hier.chainAtomSegments.index[atomIdx];
              onSelectionChange({
                chain: hier.chains.auth_asym_id.value(chainIdx),
                resseq: hier.residues.auth_seq_id.value(residueIdx),
                resname: hier.residues.label_comp_id.value(residueIdx),
              });
            } else {
              onSelectionChange(null);
            }
          } catch {
            onSelectionChange(null);
          }
        });
      }

      return plugin;
    });

    const resizeObserver = new ResizeObserver(() => {
      pluginRef.current?.canvas3d?.handleResize();
    });
    if (containerRef.current) {
      resizeObserver.observe(containerRef.current);
    }

    return () => {
      resizeObserver.disconnect();
      pluginRef.current?.dispose();
      pluginRef.current = null;
      initRef.current = null;
    };
  }, [onSelectionChange]);

  // ── Load PDB ─────────────────────────────────────────────────────────────
  const loadPdb = useCallback(async (pdbText: string, id: string, chains?: ChainInfo[]) => {
    const plugin = pluginRef.current ?? (initRef.current ? await initRef.current : null);
    if (!plugin) throw new Error('Mol* plugin not initialized');

    await plugin.clear();
    chainComponentRefs.current.clear();
    chainColorMap.current.clear();
    mutationHighlightRef.current = null;
    await plugin.canvas3dInitialized;
    applyCanvasStyling(plugin);

    const data = await plugin.builders.data.rawData({ data: pdbText, label: id });
    const trajectory = await plugin.builders.structure.parseTrajectory(data, 'pdb');
    const model = await plugin.builders.structure.createModel(trajectory);
    const structure = await plugin.builders.structure.createStructure(model, { name: 'model', params: {} });
    structureRef.current = structure;

    const { MolScriptBuilder: MS } = await import('molstar/lib/mol-script/language/builder');

    // Determine available chains if not supplied
    let chainList: Array<{ id: string; isDna: boolean }> = [];
    if (chains && chains.length > 0) {
      chainList = chains.map((c) => ({ id: c.chain_id, isDna: c.chain_type === 'dna' }));
    } else {
      // Discover chains from structure data
      const s = structure.cell.obj?.data;
      if (s) {
        const seen = new Set<string>();
        for (const unit of s.units) {
          const authChain = unit.model.atomicHierarchy.chains.auth_asym_id.value(
            unit.model.atomicHierarchy.chainAtomSegments.index[unit.elements[0]]
          );
          if (!seen.has(authChain)) {
            seen.add(authChain);
            const atomIdx = unit.elements[0];
            const compId = unit.model.atomicHierarchy.atoms.label_comp_id.value(atomIdx);
            const isDna = ['DA', 'DT', 'DC', 'DG', 'A', 'T', 'C', 'G', 'U'].includes(compId.trim());
            chainList.push({ id: authChain, isDna });
          }
        }
      }
    }

    let pIdx = 0;
    let dIdx = 0;
    let anyChainRendered = false;

    // Create per-chain components with tailored colors & dense atomistic detail
    for (const ch of chainList) {
      try {
        const color = ch.isDna
          ? DNA_PALETTE[dIdx++ % DNA_PALETTE.length]
          : PROTEIN_PALETTE[pIdx++ % PROTEIN_PALETTE.length];

        const expression = MS.struct.generator.atomGroups({
          'chain-test': MS.core.logic.or([
            MS.core.rel.eq([MS.ammp('auth_asym_id'), ch.id]),
            MS.core.rel.eq([MS.ammp('label_asym_id'), ch.id]),
          ]),
        });

        const comp = await plugin.builders.structure.tryCreateComponentFromExpression(
          structure,
          expression,
          `chain-${ch.id}`,
          { label: `Chain ${ch.id} (${ch.isDna ? 'DNA' : 'Protein'})` }
        );

        if (comp) {
          chainComponentRefs.current.set(ch.id, comp.ref);
          chainColorMap.current.set(ch.id, color);
          anyChainRendered = true;

          // Backbone cartoon with saturated chain color
          await plugin.builders.structure.representation.addRepresentation(comp, {
            type: 'cartoon',
            typeParams: { sizeFactor: 0.28 },
            color: 'uniform',
            colorParams: { value: color },
          });

          // Visible atomic bonds & molecular sidechains for atomistic depth
          await plugin.builders.structure.representation.addRepresentation(comp, {
            type: 'ball-and-stick',
            typeParams: { sizeFactor: 0.14, bondScale: 0.22, bondSpacing: 0.65 },
            color: 'element-symbol',
          });
        }
      } catch (err) {
        console.warn(`Chain component creation skipped for ${ch.id}:`, err);
      }
    }

    // Bulletproof fallback: If per-chain queries didn't yield components, render polymer
    if (!anyChainRendered) {
      try {
        const polymer = await plugin.builders.structure.tryCreateComponentStatic(structure, 'polymer');
        if (polymer) {
          await plugin.builders.structure.representation.addRepresentation(polymer, {
            type: 'cartoon',
            typeParams: { sizeFactor: 0.28 },
            color: 'chain-id',
          });
          await plugin.builders.structure.representation.addRepresentation(polymer, {
            type: 'ball-and-stick',
            typeParams: { sizeFactor: 0.14, bondScale: 0.22 },
            color: 'element-symbol',
          });
        } else {
          const allComp = await plugin.builders.structure.tryCreateComponentStatic(structure, 'all');
          if (allComp) {
            await plugin.builders.structure.representation.addRepresentation(allComp, {
              type: 'ball-and-stick',
              typeParams: { sizeFactor: 0.2 },
              color: 'chain-id',
            });
          }
        }
      } catch (err) {
        console.error('Fallback representation error:', err);
      }
    }

    // Ligands & heteroatoms (e.g. heme groups in hemoglobin, ions, small molecules)
    try {
      const ligand = await plugin.builders.structure.tryCreateComponentStatic(structure, 'ligand');
      if (ligand) {
        await plugin.builders.structure.representation.addRepresentation(ligand, {
          type: 'ball-and-stick',
          typeParams: { sizeFactor: 0.28, bondScale: 0.32 },
          color: 'element-symbol',
        });
      }
    } catch {
      // Ignore if no ligands
    }

    // Centered composition framing the complete complex prominently
    await PluginCommands.Camera.Reset(plugin, { durationMs: 400 });
  }, []);

  // ── Camera reset ────────────────────────────────────────────────────────
  const resetCamera = useCallback(() => {
    const plugin = pluginRef.current;
    if (!plugin) return;
    void PluginCommands.Camera.Reset(plugin, { durationMs: 600 });
  }, []);

  // ── Focus residue ───────────────────────────────────────────────────────
  const focusResidue = useCallback(async (chain: string, resseq: number) => {
    const plugin = pluginRef.current;
    if (!plugin) return;
    try {
      const { Script } = await import('molstar/lib/mol-script/script');
      const { MolScriptBuilder: MS } = await import('molstar/lib/mol-script/language/builder');
      const { StructureSelection } = await import('molstar/lib/mol-model/structure');

      const s = plugin.managers.structure.hierarchy.current.structures[0]?.cell?.obj?.data;
      if (!s) return;

      const sel = Script.getStructureSelection(
        (q) => q.struct.generator.atomGroups({
          'chain-test': MS.core.rel.eq([MS.ammp('auth_asym_id'), chain]),
          'residue-test': MS.core.rel.eq([MS.ammp('auth_seq_id'), resseq]),
        }),
        s
      );
      const loci = StructureSelection.toLociWithSourceUnits(sel);
      plugin.managers.camera.focusLoci(loci, { durationMs: 600, extraRadius: 4.5 });
    } catch (e) {
      console.warn('focusResidue failed:', e);
    }
  }, []);

  // ── Toggle chain visibility ─────────────────────────────────────────────
  const setChainVisibility = useCallback((chainId: string, visible: boolean) => {
    const plugin = pluginRef.current;
    if (!plugin) return;

    const ref = chainComponentRefs.current.get(chainId);
    if (!ref) return;

    const cell = plugin.state.data.select(ref)[0];
    if (cell && cell.state.isHidden === visible) {
      void PluginCommands.State.ToggleVisibility(plugin, {
        state: plugin.state.data,
        ref,
      });
    }
  }, []);

  // ── Mutation highlight ──────────────────────────────────────────────────
  const highlightMutation = useCallback(async (chain: string, resseq: number, show: boolean) => {
    const plugin = pluginRef.current;
    if (!plugin || !structureRef.current) return;

    // Remove existing highlight if any
    if (mutationHighlightRef.current) {
      const state = plugin.state.data;
      const del = state.build().delete(mutationHighlightRef.current);
      await plugin.runTask(state.updateTree(del));
      mutationHighlightRef.current = null;
    }

    if (!show) {
      plugin.managers.structure.selection.clear();
      return;
    }

    try {
      const { Script } = await import('molstar/lib/mol-script/script');
      const { MolScriptBuilder: MS } = await import('molstar/lib/mol-script/language/builder');
      const { StructureSelection } = await import('molstar/lib/mol-model/structure');

      const s = plugin.managers.structure.hierarchy.current.structures[0]?.cell?.obj?.data;
      if (!s) return;

      const sel = Script.getStructureSelection(
        (q) => q.struct.generator.atomGroups({
          'chain-test': MS.core.rel.eq([MS.ammp('auth_asym_id'), chain]),
          'residue-test': MS.core.rel.eq([MS.ammp('auth_seq_id'), resseq]),
        }),
        s
      );
      const loci = StructureSelection.toLociWithSourceUnits(sel);

      plugin.managers.structure.selection.fromLoci('set', loci);
      plugin.managers.camera.focusLoci(loci, { durationMs: 700, extraRadius: 5.0 });

      // Add prominent red spacefill highlight on mutated residue
      const expr = MS.struct.generator.atomGroups({
        'chain-test': MS.core.rel.eq([MS.ammp('auth_asym_id'), chain]),
        'residue-test': MS.core.rel.eq([MS.ammp('auth_seq_id'), resseq]),
      });

      const comp = await plugin.builders.structure.tryCreateComponentFromExpression(
        structureRef.current,
        expr,
        `mutation-${chain}-${resseq}`,
        { label: `Mutation Site ${chain}:${resseq}` }
      );

      if (comp) {
        mutationHighlightRef.current = comp.ref;
        await plugin.builders.structure.representation.addRepresentation(comp, {
          type: 'spacefill',
          typeParams: { sizeFactor: 0.65 },
          color: 'uniform',
          colorParams: { value: MUTATION_COLOR },
        });
      }
    } catch (e) {
      console.warn('highlightMutation failed:', e);
    }
  }, []);

  // ── Interface highlight ─────────────────────────────────────────────────
  const toggleInterfaceHighlight = useCallback(async (show: boolean) => {
    const plugin = pluginRef.current;
    if (!plugin || !structureRef.current) return;

    if (interfaceHighlightRef.current) {
      const state = plugin.state.data;
      const del = state.build().delete(interfaceHighlightRef.current);
      await plugin.runTask(state.updateTree(del));
      interfaceHighlightRef.current = null;
    }

    if (!show) return;

    try {
      const { MolScriptBuilder: MS } = await import('molstar/lib/mol-script/language/builder');

      // Select protein atoms within 4.5A of nucleic acids
      const expr = MS.struct.modifier.includeSurroundings({
        0: MS.struct.generator.atomGroups({
          'entity-test': MS.core.rel.eq([MS.ammp('entityType'), 'nucleic']),
        }),
        radius: 4.5,
        'as-whole-residues': true,
      });

      const comp = await plugin.builders.structure.tryCreateComponentFromExpression(
        structureRef.current,
        expr,
        'protein-dna-interface',
        { label: 'Protein-DNA Interface' }
      );

      if (comp) {
        interfaceHighlightRef.current = comp.ref;
        await plugin.builders.structure.representation.addRepresentation(comp, {
          type: 'ball-and-stick',
          typeParams: { sizeFactor: 0.28, bondScale: 0.35, bondSpacing: 0.7 },
          color: 'uniform',
          colorParams: { value: INTERFACE_COLOR },
        });
      }
    } catch (e) {
      console.warn('toggleInterfaceHighlight failed:', e);
    }
  }, []);

  // ── Switch representation ───────────────────────────────────────────────
  const setRepresentation = useCallback(async (rep: ViewerSettings['representation']) => {
    const plugin = pluginRef.current;
    if (!plugin) return;

    const struct = plugin.managers.structure.hierarchy.current.structures[0];
    if (!struct) return;

    // Remove existing representations on each chain component
    for (const comp of struct.components) {
      if (comp.cell.transform.ref === mutationHighlightRef.current ||
          comp.cell.transform.ref === interfaceHighlightRef.current) {
        continue;
      }
      await plugin.managers.structure.component.removeRepresentations([comp]);
    }

    for (const comp of struct.components) {
      if (comp.cell.transform.ref === mutationHighlightRef.current ||
          comp.cell.transform.ref === interfaceHighlightRef.current) {
        continue;
      }

      // Determine the chain color for this component
      let chainColor = Color(0xd7ff3f);
      for (const [chId, refStr] of chainComponentRefs.current.entries()) {
        if (refStr === comp.cell.transform.ref) {
          chainColor = chainColorMap.current.get(chId) || chainColor;
          break;
        }
      }

      try {
        if (rep === 'cartoon') {
          await plugin.builders.structure.representation.addRepresentation(comp.cell, {
            type: 'cartoon',
            typeParams: { sizeFactor: 0.28 },
            color: 'uniform',
            colorParams: { value: chainColor },
          });
          await plugin.builders.structure.representation.addRepresentation(comp.cell, {
            type: 'ball-and-stick',
            typeParams: { sizeFactor: 0.12, bondScale: 0.18 },
            color: 'element-symbol',
          });
        } else if (rep === 'ball-and-stick') {
          await plugin.builders.structure.representation.addRepresentation(comp.cell, {
            type: 'ball-and-stick',
            typeParams: { sizeFactor: 0.22, bondScale: 0.30, bondSpacing: 0.65 },
            color: 'element-symbol',
          });
        } else if (rep === 'stick') {
          await plugin.builders.structure.representation.addRepresentation(comp.cell, {
            type: 'ball-and-stick',
            typeParams: { sizeFactor: 0.10, bondScale: 0.20, bondSpacing: 0.5 },
            color: 'uniform',
            colorParams: { value: chainColor },
          });
        } else if (rep === 'line') {
          await plugin.builders.structure.representation.addRepresentation(comp.cell, {
            type: 'line',
            typeParams: { sizeFactor: 0.05 },
            color: 'uniform',
            colorParams: { value: chainColor },
          });
        } else if (rep === 'surface') {
          await plugin.builders.structure.representation.addRepresentation(comp.cell, {
            type: 'molecular-surface',
            typeParams: { quality: 'medium', probeRadius: 1.4, alpha: 0.85 },
            color: 'uniform',
            colorParams: { value: chainColor },
          });
        } else if (rep === 'spacefill') {
          await plugin.builders.structure.representation.addRepresentation(comp.cell, {
            type: 'spacefill',
            typeParams: { sizeFactor: 0.85 },
            color: 'uniform',
            colorParams: { value: chainColor },
          });
        }
      } catch (err) {
        console.warn(`Failed to switch representation to '${rep}':`, err);
      }
    }
  }, []);

  // ── Orient Axes ──────────────────────────────────────────────────────────
  const orientAxes = useCallback(() => {
    const plugin = pluginRef.current;
    if (!plugin) return;
    try {
      void PluginCommands.Camera.OrientAxes(plugin, { durationMs: 500 });
    } catch {
      void PluginCommands.Camera.Reset(plugin, { durationMs: 500 });
    }
  }, []);

  // ── High-Resolution Viewport Capture ─────────────────────────────────────
  const takeScreenshot = useCallback(async (filename?: string) => {
    const plugin = pluginRef.current;
    if (!plugin) return;
    try {
      await plugin.helpers.viewportScreenshot?.download(filename || 'pdna_complex.png');
    } catch (e) {
      console.warn('Screenshot capture failed:', e);
    }
  }, []);

  // ── Toggle 3D Camera Spin ────────────────────────────────────────────────
  const toggleSpin = useCallback((spin: boolean) => {
    const plugin = pluginRef.current;
    if (!plugin?.canvas3d) return;
    try {
      plugin.canvas3d.setProps((props) => {
        props.trackball.animate = spin ? { name: 'spin', params: { speed: 0.65 } } : { name: 'off', params: {} };
      });
    } catch (e) {
      console.warn('toggleSpin failed:', e);
    }
  }, []);

  useImperativeHandle(ref, () => ({
    loadPdb,
    resetCamera,
    orientAxes,
    takeScreenshot,
    focusResidue,
    setRepresentation,
    setChainVisibility,
    highlightMutation,
    toggleInterfaceHighlight,
    toggleSpin,
  }));

  return (
    <div
      ref={containerRef}
      style={{
        width: '100%',
        height: '100%',
        background: '#000000',
        position: 'relative',
        outline: 'none',
      }}
    />
  );
});

MolstarViewer.displayName = 'MolstarViewer';
export default MolstarViewer;
