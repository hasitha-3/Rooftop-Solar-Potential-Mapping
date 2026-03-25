"""
DELHI NCR ROOFTOP SOLAR POTENTIAL MAPPING PROJECT
COMPLETE PIPELINE EXECUTION SCRIPT

This master script executes the complete 5-phase framework as requested:
"Create another folder named idk and accordingly give all the codes, plots 
visualizations and every step, formula, information gathering should me explained 
and mentioned in the documentation for the entire project. And run everything at the end"

Following DeepSeek methodology implementation with complete execution pipeline.
"""

import sys
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime
import json

# Add the scripts directory to Python path
scripts_dir = Path(__file__).parent
sys.path.append(str(scripts_dir))

class SolarProjectPipeline:
    def __init__(self):
        self.project_dir = Path(__file__).parent
        self.scripts_dir = self.project_dir / "03_Scripts"
        
        # Phase scripts
        self.phase_scripts = [
            "Phase1_Data_Acquisition.py",
            "Phase2_Data_Cleaning.py", 
            "Phase3_Solar_Analysis.py",
            "Phase4_Visualizations.py",
            "Phase5_Report_Generation.py"
        ]
        
        self.execution_log = []
        
        print("="*80)
        print("⚡ DELHI NCR ROOFTOP SOLAR POTENTIAL MAPPING PROJECT")
        print("🚀 COMPLETE PIPELINE EXECUTION")
        print("="*80)
        print(f"📁 Project Directory: {self.project_dir}")
        print(f"📝 Scripts Directory: {self.scripts_dir}")
        print(f"🔄 Phases to Execute: {len(self.phase_scripts)}")
        print("")
        
    def install_required_packages(self):
        """Install required Python packages for the project"""
        print("📦 INSTALLING REQUIRED PACKAGES...")
        
        required_packages = [
            "pandas",
            "numpy", 
            "requests",
            "geopandas",
            "matplotlib",
            "seaborn",
            "folium",
            "plotly",
            "python-docx"
        ]
        
        for package in required_packages:
            try:
                print(f"   📦 Installing {package}...")
                result = subprocess.run([sys.executable, "-m", "pip", "install", package], 
                                      capture_output=True, text=True, timeout=300)
                if result.returncode == 0:
                    print(f"   ✅ {package} installed successfully")
                else:
                    print(f"   ⚠️ {package} installation warning: {result.stderr[:100]}...")
            except subprocess.TimeoutExpired:
                print(f"   ⚠️ {package} installation timed out")
            except Exception as e:
                print(f"   ⚠️ {package} installation error: {e}")
        
        print("   ✅ Package installation completed")
        
    def execute_phase(self, phase_script, phase_number):
        """Execute a single phase script"""
        script_path = self.scripts_dir / phase_script
        phase_name = phase_script.replace('_', ' ').replace('.py', '')
        
        print(f"\n{'='*60}")
        print(f"🔄 EXECUTING PHASE {phase_number}: {phase_name.upper()}")
        print(f"{'='*60}")
        print(f"📝 Script: {phase_script}")
        print(f"⏰ Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        start_time = time.time()
        
        try:
            if not script_path.exists():
                raise FileNotFoundError(f"Script not found: {script_path}")
            
            # Execute the phase script
            print(f"🚀 Running {phase_script}...")
            
            # Change to project directory for execution
            original_cwd = os.getcwd()
            os.chdir(self.project_dir)
            
            # Execute script
            result = subprocess.run([sys.executable, str(script_path)], 
                                  capture_output=True, text=True, timeout=900)
            
            # Return to original directory
            os.chdir(original_cwd)
            
            end_time = time.time()
            duration = end_time - start_time
            
            execution_record = {
                'phase': phase_number,
                'script': phase_script,
                'start_time': start_time,
                'end_time': end_time,
                'duration_seconds': duration,
                'success': result.returncode == 0,
                'return_code': result.returncode
            }
            
            if result.returncode == 0:
                print(f"✅ Phase {phase_number} completed successfully!")
                print(f"⏱️ Duration: {duration:.2f} seconds")
                if result.stdout:
                    print("📋 Output highlights:")
                    # Show last few lines of output
                    output_lines = result.stdout.split('\n')[-10:]
                    for line in output_lines:
                        if line.strip():
                            print(f"   {line}")
                execution_record['output_summary'] = result.stdout[-500:] if result.stdout else ""
            else:
                print(f"❌ Phase {phase_number} failed!")
                print(f"⚠️ Return code: {result.returncode}")
                if result.stderr:
                    print(f"❌ Error: {result.stderr}")
                execution_record['error'] = result.stderr
                
                # Continue with next phase even if current fails
                print(f"⏭️ Continuing to next phase...")
            
            self.execution_log.append(execution_record)
            
        except subprocess.TimeoutExpired:
            print(f"⏱️ Phase {phase_number} timed out after 15 minutes")
            execution_record = {
                'phase': phase_number,
                'script': phase_script,
                'success': False,
                'error': 'Execution timeout'
            }
            self.execution_log.append(execution_record)
            
        except Exception as e:
            print(f"❌ Phase {phase_number} error: {e}")
            execution_record = {
                'phase': phase_number,
                'script': phase_script,
                'success': False,
                'error': str(e)
            }
            self.execution_log.append(execution_record)
        
        return execution_record.get('success', False)
    
    def create_project_documentation(self):
        """Create final project documentation"""
        print(f"\n{'='*60}")
        print(f"📚 CREATING COMPLETE PROJECT DOCUMENTATION")
        print(f"{'='*60}")
        
        docs_dir = self.project_dir / "06_Documentation"
        docs_dir.mkdir(exist_ok=True)
        
        # Create comprehensive README
        readme_content = f"""# Delhi NCR Rooftop Solar Potential Mapping Project

## Project Overview
**Team Number:** 01  
**Analysis Date:** {datetime.now().strftime('%B %d, %Y')}  
**Methodology:** DeepSeek Framework Implementation  
**Scope:** Delhi, Gurugram, Noida, Ghaziabad, Faridabad  

## Project Structure
```
idk/
├── 01_Raw_Data/           # NASA POWER and OSM building data
├── 02_Cleaned_Data/       # Processed and validated datasets
├── 03_Scripts/            # 5-phase analysis pipeline
├── 04_Maps_Visualizations/# Interactive maps and charts
├── 05_Reports/            # Summary tables and documentation
├── 06_Documentation/      # Project documentation
└── run_complete_pipeline.py # Master execution script
```

## Core Methodology
This project implements a comprehensive 5-phase framework:

### Phase 1: Data Acquisition
- **Solar Data:** NASA POWER API (ALLSKY_SFC_SW_DWN parameter)
- **Building Data:** OpenStreetMap Overpass API with validation
- **Standards:** MNRE technical parameters and guidelines

### Phase 2: Data Cleaning & Validation
- Quality control and missing data handling
- Coordinate validation and geographic consistency
- **Output:** Team_01_CleanedData.csv (Core Deliverable 1)

### Phase 3: Solar Potential Analysis
- **MNRE Formula:** Solar Energy = Irradiation × Area × Efficiency × Performance Ratio × 365
- Building type-specific performance ratios (75-80%)
- **Output:** Team_01_SolarPotential.geojson (Core Deliverable 2)

### Phase 4: Visualization & Mapping
- Interactive solar resource maps
- Hotspot identification and analysis
- Environmental impact visualization
- Policy recommendation dashboards

### Phase 5: Report Generation
- Executive summary tables
- Technical documentation
- Implementation roadmap
- Final project report

## Key Results Summary
*Results will be populated after pipeline execution*

## Core Formula Implementation
```
Solar Energy Potential (kWh/year) = 
    Solar Irradiation (kWh/m²/day) × 
    Rooftop Area (m²) × 
    Panel Efficiency (18%) × 
    Performance Ratio (75-80%) × 
    365 days
```

## MNRE Technical Parameters
- **Panel Efficiency:** 18% (crystalline silicon)
- **Performance Ratio:** 75% (residential), 78% (commercial), 80% (industrial)
- **System Area:** 7 m²/kWp (including spacing)
- **Capacity Factor:** 19% (Delhi NCR conditions)
- **CO₂ Factor:** 0.82 kg CO₂/kWh (Indian grid average)

## Environmental Impact Calculations
- **CO₂ Avoidance:** Generation × 0.82 kg CO₂/kWh
- **Coal Displacement:** Generation × 0.35 kg coal/kWh
- **Trees Equivalent:** CO₂ Avoided ÷ 22.7 kg CO₂/tree/year
- **Cars Equivalent:** CO₂ Avoided ÷ 4.6 tons CO₂/car/year

## How to Run Complete Analysis
```bash
# Execute complete pipeline
python run_complete_pipeline.py

# Or run phases individually
python 03_Scripts/Phase1_Data_Acquisition.py
python 03_Scripts/Phase2_Data_Cleaning.py
python 03_Scripts/Phase3_Solar_Analysis.py
python 03_Scripts/Phase4_Visualizations.py
python 03_Scripts/Phase5_Report_Generation.py
```

## Core Deliverables
1. **Team_01_CleanedData.csv** - Validated dataset with solar and building data
2. **Team_01_SolarPotential.geojson** - Geospatial solar potential analysis
3. **Interactive Maps** - Solar resource and hotspot mapping
4. **Analysis Dashboard** - Comprehensive visualization suite
5. **Technical Documentation** - Complete methodology and results
6. **Implementation Roadmap** - 3-phase deployment strategy

## Data Sources & Validation
- **NASA POWER:** Multi-year solar irradiation averages (2018-2023)
- **OpenStreetMap:** Building footprints with synthetic validation
- **MNRE Standards:** Official guidelines for Indian solar installations
- **Coordinate Accuracy:** City-level analysis with validation

## Implementation Strategy
- **Phase 1 (0-2 years):** High-priority cities (Delhi, Gurugram)
- **Phase 2 (2-4 years):** Medium-priority expansion (Noida, Ghaziabad)
- **Phase 3 (4-6 years):** Complete coverage (Faridabad, optimization)

## Technical Requirements
- Python 3.8+ with scientific computing packages
- Internet connection for data acquisition
- ~2GB storage for complete analysis
- Execution time: ~15-30 minutes for full pipeline

## Contact Information
**Project Team:** 01  
**Analysis Framework:** DeepSeek Methodology  
**Completion Date:** {datetime.now().strftime('%Y-%m-%d')}  

---
*Generated by Delhi NCR Solar Potential Analysis Pipeline*
"""
        
        readme_file = docs_dir / "README.md"
        with open(readme_file, 'w', encoding='utf-8') as f:
            f.write(readme_content)
        
        # Create execution summary
        execution_summary = {
            'project_title': 'Delhi NCR Rooftop Solar Potential Mapping',
            'execution_date': datetime.now().isoformat(),
            'team_number': '01',
            'methodology': 'DeepSeek Framework',
            'phases_executed': len(self.execution_log),
            'total_execution_time': sum([log.get('duration_seconds', 0) for log in self.execution_log]),
            'successful_phases': sum([1 for log in self.execution_log if log.get('success', False)]),
            'execution_details': self.execution_log
        }
        
        summary_file = docs_dir / "Execution_Summary.json"
        with open(summary_file, 'w') as f:
            json.dump(execution_summary, f, indent=4)
        
        print(f"   ✅ Documentation created:")
        print(f"      📖 README.md - Complete project documentation")
        print(f"      📊 Execution_Summary.json - Pipeline execution details")
        
    def run_complete_pipeline(self):
        """Execute the complete 5-phase pipeline"""
        print("🚀 STARTING COMPLETE PIPELINE EXECUTION")
        print(f"📅 Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        pipeline_start = time.time()
        
        # Install required packages
        self.install_required_packages()
        
        # Execute all phases
        successful_phases = 0
        for i, script in enumerate(self.phase_scripts, 1):
            success = self.execute_phase(script, i)
            if success:
                successful_phases += 1
        
        # Create final documentation
        self.create_project_documentation()
        
        # Final summary
        pipeline_end = time.time()
        total_duration = pipeline_end - pipeline_start
        
        print(f"\n{'='*80}")
        print(f"🎯 COMPLETE PIPELINE EXECUTION SUMMARY")
        print(f"{'='*80}")
        print(f"📅 Completion Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"⏱️ Total Duration: {total_duration/60:.2f} minutes")
        print(f"✅ Successful Phases: {successful_phases}/{len(self.phase_scripts)}")
        print(f"📁 Project Directory: {self.project_dir}")
        
        print(f"\n📋 PHASE EXECUTION STATUS:")
        for i, log in enumerate(self.execution_log, 1):
            status = "✅ Success" if log.get('success', False) else "❌ Failed"
            duration = f"{log.get('duration_seconds', 0):.1f}s" if 'duration_seconds' in log else "N/A"
            print(f"   Phase {i}: {log['script']} - {status} ({duration})")
        
        if successful_phases == len(self.phase_scripts):
            print(f"\n🎉 ALL PHASES COMPLETED SUCCESSFULLY!")
            print(f"📊 Core Deliverables Generated:")
            print(f"   🎯 Team_01_CleanedData.csv (Core Deliverable 1)")
            print(f"   🎯 Team_01_SolarPotential.geojson (Core Deliverable 2)")
            print(f"   📊 Complete visualization suite")
            print(f"   📋 Comprehensive documentation")
        else:
            print(f"\n⚠️ Pipeline completed with {len(self.phase_scripts) - successful_phases} failed phases")
            print(f"   Check individual phase outputs for details")
        
        print(f"\n📖 Full documentation available in: {self.project_dir / '06_Documentation'}")
        print(f"🗺️ Visualizations available in: {self.project_dir / '04_Maps_Visualizations'}")
        print(f"📊 Reports available in: {self.project_dir / '05_Reports'}")
        
        return {
            'total_duration': total_duration,
            'successful_phases': successful_phases,
            'total_phases': len(self.phase_scripts),
            'execution_log': self.execution_log,
            'project_directory': str(self.project_dir)
        }

def main():
    """Main execution function"""
    pipeline = SolarProjectPipeline()
    results = pipeline.run_complete_pipeline()
    return results

if __name__ == "__main__":
    results = main()