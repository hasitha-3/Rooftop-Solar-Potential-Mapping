"""
COMPLETE PROJECT EXECUTION SCRIPT
Runs all analysis codes in check1 folder in the correct order

Date: October 8, 2025
Project: Delhi NCR Solar Potential Analysis
"""

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

class ProjectExecutor:
    def __init__(self):
        self.project_dir = Path(__file__).parent
        self.scripts_dir = self.project_dir / "03_Scripts"
        self.execution_log = []
        self.start_time = datetime.now()
        
        print("=" * 80)
        print("  DELHI NCR SOLAR POTENTIAL ANALYSIS - COMPLETE EXECUTION")
        print("=" * 80)
        print(f"\nStart Time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Project Directory: {self.project_dir}")
        print("")
        
    def run_script(self, script_path, description):
        """Run a Python script and log results"""
        print("\n" + "="*80)
        print(f"EXECUTING: {description}")
        print(f"Script: {script_path.name}")
        print("="*80)
        
        start = time.time()
        
        try:
            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(self.project_dir),
                capture_output=True,
                text=True,
                timeout=600  # 10 minute timeout per script
            )
            
            duration = time.time() - start
            
            if result.returncode == 0:
                status = "SUCCESS"
                print(f"\n✅ {description} completed successfully!")
                print(f"⏱️  Duration: {duration:.2f} seconds")
            else:
                status = "FAILED"
                print(f"\n❌ {description} failed!")
                print(f"Error: {result.stderr[:500]}")
                
            self.execution_log.append({
                'script': script_path.name,
                'description': description,
                'status': status,
                'duration': duration,
                'returncode': result.returncode
            })
            
            return result.returncode == 0
            
        except subprocess.TimeoutExpired:
            print(f"\n⏰ {description} timed out (>10 minutes)")
            self.execution_log.append({
                'script': script_path.name,
                'description': description,
                'status': 'TIMEOUT',
                'duration': 600,
                'returncode': -1
            })
            return False
            
        except Exception as e:
            print(f"\n❌ Error running {description}: {e}")
            self.execution_log.append({
                'script': script_path.name,
                'description': description,
                'status': 'ERROR',
                'duration': time.time() - start,
                'error': str(e)
            })
            return False
    
    def execute_pipeline(self):
        """Execute all scripts in order"""
        
        print("\n" + "="*80)
        print("PHASE 1: CORE ANALYSIS PIPELINE")
        print("="*80)
        
        # Phase 1-5: Core Pipeline
        pipeline_scripts = [
            (self.scripts_dir / "Phase1_Data_Acquisition.py", "Phase 1: Data Acquisition (NASA POWER + Building Data)"),
            (self.scripts_dir / "Phase2_Data_Cleaning.py", "Phase 2: Data Cleaning & Validation"),
            (self.scripts_dir / "Phase3_Solar_Analysis.py", "Phase 3: Solar Potential Analysis (MNRE Formula)"),
            (self.scripts_dir / "Phase4_Visualizations.py", "Phase 4: Visualizations (Charts & Maps)"),
            (self.scripts_dir / "Phase5_Report_Generation.py", "Phase 5: Report Generation"),
        ]
        
        for script_path, description in pipeline_scripts:
            if script_path.exists():
                success = self.run_script(script_path, description)
                if not success:
                    print(f"\n⚠️  Warning: {description} had issues but continuing...")
            else:
                print(f"\n⚠️  Skipping {description} - file not found")
        
        print("\n" + "="*80)
        print("PHASE 2: COMPLETE ANALYSIS & ML")
        print("="*80)
        
        # Phase 4 Extended: ML and Complete Analysis
        extended_scripts = [
            (self.scripts_dir / "Phase4_Complete_Analysis.py", "Complete Analysis (All Metrics)"),
            (self.scripts_dir / "Phase4_ML_Training_Predictions.py", "ML Training & Future Predictions"),
            (self.scripts_dir / "Complete_Visualization_Suite.py", "Complete Visualization Suite"),
        ]
        
        for script_path, description in extended_scripts:
            if script_path.exists():
                success = self.run_script(script_path, description)
                if not success:
                    print(f"\n⚠️  Warning: {description} had issues but continuing...")
            else:
                print(f"\n⚠️  Skipping {description} - file not found")
        
        print("\n" + "="*80)
        print("PHASE 3: EV INTEGRATION ANALYSIS")
        print("="*80)
        
        # EV Analysis Scripts
        ev_scripts = [
            (self.project_dir / "EV_Solar_Integration_Analysis.py", "EV-Solar Integration Analysis"),
            (self.project_dir / "Detailed_EV_Impact_Analysis.py", "Detailed EV Impact Analysis"),
            (self.project_dir / "Final_EV_Summary.py", "Final EV Summary"),
        ]
        
        for script_path, description in ev_scripts:
            if script_path.exists():
                success = self.run_script(script_path, description)
                if not success:
                    print(f"\n⚠️  Warning: {description} had issues but continuing...")
            else:
                print(f"\n⚠️  Skipping {description} - file not found")
    
    def print_summary(self):
        """Print execution summary"""
        end_time = datetime.now()
        total_duration = (end_time - self.start_time).total_seconds()
        
        print("\n" + "="*80)
        print("  EXECUTION SUMMARY")
        print("="*80)
        
        print(f"\nStart Time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"End Time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total Duration: {total_duration:.2f} seconds ({total_duration/60:.1f} minutes)")
        
        print(f"\nScripts Executed: {len(self.execution_log)}")
        
        success_count = sum(1 for log in self.execution_log if log['status'] == 'SUCCESS')
        failed_count = sum(1 for log in self.execution_log if log['status'] in ['FAILED', 'ERROR', 'TIMEOUT'])
        
        print(f"✅ Successful: {success_count}")
        print(f"❌ Failed: {failed_count}")
        
        print("\nDetailed Results:")
        print("-" * 80)
        for log in self.execution_log:
            status_icon = "✅" if log['status'] == 'SUCCESS' else "❌"
            print(f"{status_icon} {log['description']:<50} | {log['duration']:>6.1f}s | {log['status']}")
        
        print("\n" + "="*80)
        print("  OUTPUT FILES LOCATION")
        print("="*80)
        print("\nCore Deliverables:")
        print("  📊 02_Cleaned_Data/Team_01_CleanedData.csv")
        print("  🗺️  04_Maps_Visualizations/Team_01_SolarPotential.geojson")
        
        print("\nVisualizations:")
        print("  📈 04_Maps_Visualizations/Charts/")
        print("  🗺️  04_Maps_Visualizations/Maps/")
        print("  💻 04_Maps_Visualizations/Interactive/")
        
        print("\nReports:")
        print("  📋 05_Reports/REALISTIC_SUMMARY_TABLE.csv")
        print("  📄 05_Reports/REALISTIC_FINAL_RESULTS.json")
        print("  🚗 05_Reports/EV_Integration/")
        
        print("\nDocumentation:")
        print("  📚 06_Documentation/COMPREHENSIVE_DOCUMENTATION.md")
        print("  📖 06_Documentation/README.md")
        
        print("\n" + "="*80)
        if failed_count == 0:
            print("  ✅ ALL SCRIPTS EXECUTED SUCCESSFULLY!")
        else:
            print(f"  ⚠️  {failed_count} SCRIPT(S) HAD ISSUES - CHECK LOGS ABOVE")
        print("="*80)

def main():
    """Main execution function"""
    executor = ProjectExecutor()
    
    try:
        executor.execute_pipeline()
    except KeyboardInterrupt:
        print("\n\n⚠️  Execution interrupted by user!")
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
    finally:
        executor.print_summary()

if __name__ == "__main__":
    main()
