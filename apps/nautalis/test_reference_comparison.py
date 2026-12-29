"""Checks for frozen inputs, native setup recovery and matched run configuration."""
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('comparison',ROOT/'scripts/run_reference_comparison.py')
comparison=importlib.util.module_from_spec(spec);spec.loader.exec_module(comparison)


class ComparisonTests(unittest.TestCase):
    def test_native_build_search_excludes_documentation_before_basename_deduplication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);nasa=root/'src/AmesGCM';(nasa/'build_run/bin').mkdir(parents=True)
            diagnostic=root/'src/FMS/diag_manager/diag_manager.F90';diagnostic.parent.mkdir(parents=True)
            diagnostic.write_text('if (output_fields(out_num)%last_output > time) CYCLE\n')
            (nasa/'build_run/bin/mkmf.template.gnu').write_text('CFLAGS = -D__GFORTRAN $(CPPFLAGS) $(MARS_CPP) $(FFLAGS)\n')
            line='${listpaths} -o "$execdir/atmos_cubed/pathnames_atmos_cubed" "$src_fv3"'
            (nasa/'build_run/compile.bash').write_text(line+'\n')
            def build(arguments,**kwargs):
                self.assertIn('if (.not.output_fields(out_num)%static) then\n'
                    'if (output_fields(out_num)%last_output > time) CYCLE\nendif',diagnostic.read_text())
                script=Path(arguments[1]).read_text()
                self.assertIn('"$src_fv3/model" "$src_fv3/tools" "$src_fv3/GFDL_tools"',script)
                self.assertNotIn('"$src_fv3"',script)
                # Directory order must not let a duplicate documentation example hide model code.
                tree=root/'src/GFDL_atmos_cubed_sphere'
                for directory in ('docs/example','model','tools','GFDL_tools'):
                    (tree/directory).mkdir(parents=True,exist_ok=True)
                (tree/'docs/example/fv_eta.F90').write_text('documentation example')
                (tree/'tools/fv_eta.F90').write_text('model implementation')
                # A shebang cannot hold an interpreter path containing spaces, so a
                # shell wrapper runs the Python helper with the quoted interpreter.
                helper=root/'listpaths.py';listing=root/'listpaths'
                listing.write_text('#!/bin/sh\nexec '+shlex.quote(sys.executable)+' '+shlex.quote(str(helper))+' "$@"\n')
                helper.write_text('import sys\nfrom pathlib import Path\npaths={}\n'
                    'for directory in sys.argv[3:]:\n'
                    ' for p in sorted(Path(directory).rglob("*.F90")): paths.setdefault(p.name,p)\n'
                    'Path(sys.argv[2]).write_text("\\n".join(map(str,paths.values())))\n')
                listing.chmod(0o755)
                target=root/'exec/atmos_cubed';target.mkdir(parents=True,exist_ok=True)
                subprocess.run(['/bin/bash',arguments[1]],check=True,env=dict(os.environ,
                    listpaths=str(listing),execdir=str(root/'exec'),src_fv3=str(tree)))
                selected=(target/'pathnames_atmos_cubed').read_text()
                self.assertEqual(Path(selected).read_text(),'model implementation')
                binary=root/'exec/exec.gnu.mars3.2/FMS_MARS.x';binary.parent.mkdir(parents=True,exist_ok=True)
                binary.write_bytes(b'fixture')
            with patch.object(comparison,'fetch_sources',return_value=nasa),patch.object(comparison,'INPUTS',{}),\
                 patch.object(comparison.subprocess,'check_output',return_value='fixture'),\
                 patch.object(comparison,'execute',side_effect=build):
                comparison.prepare_native(root)
                first=diagnostic.read_text();comparison.prepare_native(root)
                self.assertEqual(diagnostic.read_text(),first)
                diagnostic.write_text('changed source')
                with self.assertRaisesRegex(ValueError,'static diagnostic time gate differs'):
                    comparison.prepare_native(root)

    def test_partial_checkout_resumes_without_replacing_a_different_revision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'repository';source.mkdir()
            def git(*arguments):
                return subprocess.check_output(['git',*map(str,arguments)],text=True,stderr=subprocess.DEVNULL).strip()
            git('init',source);git('-C',source,'config','user.name','Test')
            git('-C',source,'config','user.email','test@example.invalid')
            (source/'physics.f90').write_text('! original physics\n')
            git('-C',source,'add','.');git('-C',source,'commit','-m','reference')
            pin=git('-C',source,'rev-parse','HEAD')
            target=root/'cache';git('init',target)
            comparison.checkout_repository(target,str(source),pin)
            self.assertEqual((target/'physics.f90').read_text(),'! original physics\n')
            comparison.checkout_repository(target,str(source),pin)
            with self.assertRaisesRegex(ValueError,'revision differs'):
                comparison.checkout_repository(target,str(source),'0'*40)

    def test_native_configuration_changes_resolution_and_keeps_the_physical_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);nasa=root/'release';(nasa/'build_run').mkdir(parents=True)
            (nasa/'data').mkdir()
            for name in comparison.INPUTS: (nasa/'data'/name).write_bytes(b'fixture')
            (nasa/'build_run/fms_mars_clouds_v3.2').write_text('''exit 91
cat > diag_table <<EOF
$name
EOF
cat > field_table <<EOF
"TRACER", "atmos_mod", "vap_mass_mom"
EOF
cat > input.nml.unexpanded <<\\EOF
 &fv_core_nml
 layout=$TILE_LAYOUT, npx=$NPX, npy=$NPX, npz=$NPZ,
 p_ref=$PREF, dry_mass=$PREF, k_split=$NKS, n_split=$NNS, nord=$NORD,
 /
 &main_nml
 days=$days, dt_atmos=$DTA,
 /
 &mars_physics_nml
 do_co2_condensation_cycle=T,
 /
 &diag_manager_nml
 issue_oor_warnings=F,
 &test_case_nml
 test_case=11
 /
\\EOF
''')
            for resolution,ranks,cells,layout,split in (('C24',6,25,'1,1',3),('C48',12,49,'1,2',6)):
                output=root/resolution;output.mkdir()
                from apps.nautalis.download import hash_tree
                def simulate(command,cwd,env):
                    self.assertEqual(command[-2:], [str(ranks),'native'])
                    self.assertEqual((cwd/'INPUT/mars_topo.nc').resolve(),(nasa/'data/mars_topo_mola16.nc').resolve())
                    self.assertEqual((cwd/'INPUT/dust_cycle.nc').resolve(),(nasa/'data/DustScenario_MY30.nc').resolve())
                    (cwd/'RESTART/state.nc').write_bytes(b'state')
                with patch.object(comparison,'execute',simulate):
                    comparison.run_native(nasa,root,output,resolution,100,'native',{})
                self.assertIn('RESTART/state.nc',hash_tree(output))
                text=(output/'input.nml').read_text()
                self.assertIn(f'npx={cells}',text);self.assertIn(f'layout={layout}',text)
                self.assertIn(f'k_split={split}',text);self.assertIn('npz=56',text)
                self.assertIn('days=100, dt_atmos=231',text)
                self.assertIn('do_co2_condensation_cycle=T',text)
                self.assertIn(' /\n\n &test_case_nml',text)
                self.assertNotIn('$',text)
            with self.assertRaisesRegex(ValueError,'C24 or C48'):
                comparison.native_inputs(nasa,root/'unsupported','C36',100)

    def test_prepared_native_cache_rejects_changed_inputs_code_and_executable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'inputs').mkdir();(root/'src').mkdir()
            data=root/'inputs/map.nc';data.write_bytes(b'physical input')
            source=root/'src/physics.f90';source.write_text('! source\n')
            binary=root/'FMS_MARS.x';binary.write_bytes(b'executable fixture')
            inputs={'map.nc':comparison.digest(data)}
            details=dict(framework='native',revision='frozen',inputs_sha256=inputs,
                executable=str(binary),executable_sha256=comparison.digest(binary),
                source_sha256=comparison.source_hashes(root/'src'))
            with patch.object(comparison,'INPUTS',inputs):
                check=lambda:comparison.validate_prepared(root,details,'native','frozen')
                check();data.write_bytes(b'changed input')
                with self.assertRaisesRegex(ValueError,'cached input changed'): check()
                data.write_bytes(b'physical input');source.write_text('! changed physics\n')
                with self.assertRaisesRegex(ValueError,'executable or source changed'): check()
                source.write_text('! source\n');binary.write_bytes(b'changed executable')
                with self.assertRaisesRegex(ValueError,'executable or source changed'): check()

    def test_installed_framework_cache_ignores_bytecode_but_rejects_changed_physics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);installed=root/'installed';installed.mkdir()
            source=installed/'physics.py';source.write_text('value=1\n')
            details=dict(framework='dinosaur',revision='frozen',inputs_sha256={},
                installed_source=str(installed),installed_source_sha256=comparison.source_hashes(installed))
            with patch.object(comparison,'INPUTS',{}):
                check=lambda:comparison.validate_prepared(root,details,'dinosaur','frozen')
                check();(installed/'__pycache__').mkdir();(installed/'__pycache__/physics.pyc').touch();check()
                source.write_text('value=2\n')
                with self.assertRaisesRegex(ValueError,'framework source changed'): check()
                with self.assertRaisesRegex(ValueError,'identity differs'):
                    comparison.validate_prepared(root,details,'dinosaur','different')

    def test_gpu_jobs_reject_preparation_and_cpu_only_native_work(self):
        with patch.dict(os.environ,EXPERIMENT_GPU='1'):
            for framework,resolution,arguments in (('native','C24',[]),('dinosaur','T21',['--prepare-only'])):
                with patch.object(sys,'argv',['comparison',*arguments]):
                    with self.assertRaises(SystemExit): comparison.main(framework,resolution)


if __name__=='__main__': unittest.main()
