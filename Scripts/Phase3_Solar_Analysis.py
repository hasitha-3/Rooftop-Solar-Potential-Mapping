"""
DELHI NCR ROOFTOP SOLAR POTENTIAL MAPPING PROJECT
Phase 3: Analysis & Geospatial Processing

Core Deliverable 2: Team_XX_SolarPotential.geojson
Domain-Specific: Energy & Emissions Analysis

This script implements the comprehensive solar potential calculation using the exact
formula from DeepSeek methodology:

Solar Energy Potential (kWh/year) = Solar Irradiation (kWh/m²/day) × 
                                   Rooftop Area (m²) × 
                                   Panel Efficiency × 
                                   Performance Ratio × 365

Following DeepSeek framework for:
1. Rooftop solar potential calculations
2. Zonal analysis and hotspot identification
3. GeoJSON creation with complete attributes
4. Environmental impact assessment
"""

import pandas as pd
import numpy as np
import geopandas as gpd
import json
from pathlib import Path
from datetime import datetime
from shapely.geometry import Point, Polygon
import warnings
warnings.filterwarnings('ignore')

class SolarPotentialAnalyzer:
    def __init__(self, team_number="01"):
        self.team_number = team_number
        self.project_dir = Path(__file__).parent.parent
        
        # Define directories
        self.cleaned_data_dir = self.project_dir / "02_Cleaned_Data"
        self.raw_data_dir = self.project_dir / "01_Raw_Data"
        self.analysis_dir = self.project_dir / "04_Maps_Visualizations"
        self.docs_dir = self.project_dir / "06_Documentation"
        
        # Create analysis directory
        self.analysis_dir.mkdir(exist_ok=True)
        
        # MNRE Formula Parameters (from DeepSeek methodology)
        self.mnre_formula_params = {
            'panel_efficiency': 0.18,           # 18% (MNRE standard)
            'performance_ratio_residential': 0.75,  # 75% for residential
            'performance_ratio_commercial': 0.78,   # 78% for commercial
            'performance_ratio_industrial': 0.80,   # 80% for industrial
            'days_per_year': 365,
            'co2_emission_factor': 0.82,        # kg CO2/kWh (Indian grid)
            'coal_displacement_factor': 0.35,    # kg coal/kWh
            'area_per_kwp': 7.0,                # m² per kWp (including spacing)
            'capacity_factor': 0.19             # 19% capacity factor for Delhi
        }
        
        print(f"⚡ Delhi NCR Solar Potential Analyzer Initialized")
        print(f"👥 Team Number: {self.team_number}")
        print(f"📊 Analysis Directory: {self.analysis_dir}")
        print(f"📐 MNRE Formula Parameters Loaded")
        
    def load_cleaned_data(self):
        """
        Load the cleaned dataset from Phase 2
        """
        print(f"\n📂 LOADING CLEANED DATASET...")
        
        cleaned_file = self.cleaned_data_dir / f"Team_{self.team_number}_CleanedData.csv"
        
        if not cleaned_file.exists():
            print(f"   ❌ Cleaned data file not found: {cleaned_file}")
            return None
        
        try:
            df = pd.read_csv(cleaned_file)
            print(f"   ✅ Loaded: {len(df)} cities")
            print(f"   📊 Columns: {len(df.columns)}")
            print(f"   🗺️ Cities: {', '.join(df['city'].tolist())}")
            
            return df
            
        except Exception as e:
            print(f"   ❌ Error loading cleaned data: {e}")
            return None
    
    def calculate_detailed_solar_potential(self, df):
        """
        Calculate comprehensive solar potential using exact MNRE formula
        Solar Energy Potential (kWh/year) = Solar Irradiation × Area × Efficiency × Performance Ratio × 365
        """
        print(f"\n⚡ CALCULATING DETAILED SOLAR POTENTIAL...")
        print(f"   📐 Using MNRE Formula: E = I × A × η × PR × 365")
        
        # Create detailed calculations DataFrame
        detailed_df = df.copy()
        
        # Load building type distribution for more accurate calculations
        building_dist_file = self.cleaned_data_dir / "Building_Type_Distribution.csv"
        if building_dist_file.exists():
            building_types = pd.read_csv(building_dist_file, index_col=0)
            print(f"   🏢 Building type distribution loaded")
        else:
            # Use estimated distribution
            building_types = None
            print(f"   ⚠️  Using estimated building type distribution")
        
        # Calculate solar potential for each building type
        for i, row in detailed_df.iterrows():
            city = row['city']
            solar_irradiation = row['daily_solar_kwh_m2']  # kWh/m²/day
            total_rooftop_area_m2 = row['total_rooftop_km2'] * 1_000_000  # Convert km² to m²
            
            # Estimate building type distribution if not available
            if building_types is not None and city in building_types.index:
                residential_buildings = building_types.loc[city, ('building_id', 'residential')] if ('building_id', 'residential') in building_types.columns else 0
                commercial_buildings = building_types.loc[city, ('building_id', 'commercial')] if ('building_id', 'commercial') in building_types.columns else 0
                industrial_buildings = building_types.loc[city, ('building_id', 'industrial')] if ('building_id', 'industrial') in building_types.columns else 0
                
                total_buildings = residential_buildings + commercial_buildings + industrial_buildings
                if total_buildings > 0:
                    res_ratio = residential_buildings / total_buildings
                    com_ratio = commercial_buildings / total_buildings
                    ind_ratio = industrial_buildings / total_buildings
                else:
                    # Default ratios for Delhi NCR
                    res_ratio, com_ratio, ind_ratio = 0.70, 0.20, 0.10
            else:
                # Default building type ratios for Delhi NCR
                res_ratio, com_ratio, ind_ratio = 0.70, 0.20, 0.10
            
            # Distribute rooftop area by building type
            residential_area_m2 = total_rooftop_area_m2 * res_ratio
            commercial_area_m2 = total_rooftop_area_m2 * com_ratio
            industrial_area_m2 = total_rooftop_area_m2 * ind_ratio
            
            # Apply MNRE formula for each building type
            # Solar Energy Potential (kWh/year) = I × A × η × PR × 365
            
            # Residential calculations
            residential_annual_kwh = (
                solar_irradiation * 
                residential_area_m2 * 
                self.mnre_formula_params['panel_efficiency'] * 
                self.mnre_formula_params['performance_ratio_residential'] * 
                self.mnre_formula_params['days_per_year']
            )
            
            # Commercial calculations
            commercial_annual_kwh = (
                solar_irradiation * 
                commercial_area_m2 * 
                self.mnre_formula_params['panel_efficiency'] * 
                self.mnre_formula_params['performance_ratio_commercial'] * 
                self.mnre_formula_params['days_per_year']
            )
            
            # Industrial calculations
            industrial_annual_kwh = (
                solar_irradiation * 
                industrial_area_m2 * 
                self.mnre_formula_params['panel_efficiency'] * 
                self.mnre_formula_params['performance_ratio_industrial'] * 
                self.mnre_formula_params['days_per_year']
            )
            
            # Total annual generation
            total_annual_kwh = residential_annual_kwh + commercial_annual_kwh + industrial_annual_kwh
            total_annual_mwh = total_annual_kwh / 1000  # Convert to MWh
            
            # Calculate installed capacity (MW)
            total_capacity_mw = total_rooftop_area_m2 / self.mnre_formula_params['area_per_kwp'] / 1000
            
            # Environmental impact calculations
            annual_co2_avoided_kg = total_annual_kwh * self.mnre_formula_params['co2_emission_factor']
            annual_co2_avoided_tons = annual_co2_avoided_kg / 1000
            
            coal_displaced_kg = total_annual_kwh * self.mnre_formula_params['coal_displacement_factor']
            coal_displaced_tons = coal_displaced_kg / 1000
            
            # Trees equivalent (1 tree sequesters ~22.7 kg CO2/year)
            trees_equivalent = annual_co2_avoided_kg / 22.7
            
            # Cars off road equivalent (average car emits ~4.6 tons CO2/year)
            cars_equivalent = annual_co2_avoided_tons / 4.6
            
            # Update DataFrame with detailed calculations
            detailed_df.loc[i, 'residential_area_m2'] = residential_area_m2
            detailed_df.loc[i, 'commercial_area_m2'] = commercial_area_m2
            detailed_df.loc[i, 'industrial_area_m2'] = industrial_area_m2
            
            detailed_df.loc[i, 'residential_annual_generation_kwh'] = residential_annual_kwh
            detailed_df.loc[i, 'commercial_annual_generation_kwh'] = commercial_annual_kwh
            detailed_df.loc[i, 'industrial_annual_generation_kwh'] = industrial_annual_kwh
            
            detailed_df.loc[i, 'total_solar_capacity_mw'] = total_capacity_mw
            detailed_df.loc[i, 'total_annual_generation_mwh'] = total_annual_mwh
            detailed_df.loc[i, 'annual_co2_avoided_tons'] = annual_co2_avoided_tons
            detailed_df.loc[i, 'coal_displaced_tons_per_year'] = coal_displaced_tons
            detailed_df.loc[i, 'trees_equivalent'] = trees_equivalent
            detailed_df.loc[i, 'cars_off_road_equivalent'] = cars_equivalent
            
            # Calculate performance metrics
            detailed_df.loc[i, 'capacity_factor'] = self.mnre_formula_params['capacity_factor']
            detailed_df.loc[i, 'energy_density_kwh_per_m2'] = total_annual_kwh / total_rooftop_area_m2
            detailed_df.loc[i, 'solar_intensity_index'] = solar_irradiation / 5.0  # Normalized to 5 kWh/m²/day
            
        # Add calculation metadata
        detailed_df['calculation_timestamp'] = datetime.now().isoformat()
        detailed_df['mnre_formula_version'] = '2023'
        detailed_df['calculation_method'] = 'MNRE_Standard_Formula'
        
        # Calculate rankings
        detailed_df['capacity_rank'] = detailed_df['total_solar_capacity_mw'].rank(method='dense', ascending=False).astype(int)
        detailed_df['generation_rank'] = detailed_df['total_annual_generation_mwh'].rank(method='dense', ascending=False).astype(int)
        detailed_df['co2_savings_rank'] = detailed_df['annual_co2_avoided_tons'].rank(method='dense', ascending=False).astype(int)
        
        print(f"   ✅ Detailed calculations completed for {len(detailed_df)} cities")
        print(f"   📊 Total Delhi NCR Potential:")
        print(f"      🔋 Capacity: {detailed_df['total_solar_capacity_mw'].sum():.0f} MW")
        print(f"      ⚡ Generation: {detailed_df['total_annual_generation_mwh'].sum():.0f} MWh/year")
        print(f"      🌱 CO₂ Avoided: {detailed_df['annual_co2_avoided_tons'].sum():.0f} tons/year")
        
        return detailed_df
    
    def create_geospatial_dataset(self, detailed_df):
        """
        Create GeoJSON dataset with complete spatial information
        Core Deliverable 2: Team_XX_SolarPotential.geojson
        """
        print(f"\n🗺️ CREATING GEOSPATIAL DATASET (CORE DELIVERABLE 2)...")
        
        # Create point geometries for cities
        geometry = [Point(row['longitude_first'], row['latitude_first']) for _, row in detailed_df.iterrows()]
        
        # Create GeoDataFrame
        gdf = gpd.GeoDataFrame(detailed_df, geometry=geometry, crs='EPSG:4326')
        
        # Add spatial attributes for better analysis
        gdf['spatial_region'] = 'Delhi_NCR'
        gdf['country'] = 'India'
        gdf['coordinate_system'] = 'WGS84_EPSG4326'
        
        # Create city boundaries (simplified circles for demonstration)
        # In real implementation, would use actual administrative boundaries
        city_radius_km = {
            'Delhi': 25,      # Approximate radius in km
            'Gurugram': 15,
            'Noida': 12, 
            'Ghaziabad': 10,
            'Faridabad': 10
        }
        
        # Add approximate boundary circles
        boundary_geometries = []
        for _, row in gdf.iterrows():
            city = row['city']
            radius = city_radius_km.get(city, 10)  # Default 10km radius
            
            # Create circle approximation (in degrees, roughly)
            center = Point(row['longitude_first'], row['latitude_first'])
            # 1 degree ≈ 111 km at equator
            radius_deg = radius / 111.0
            circle = center.buffer(radius_deg)
            boundary_geometries.append(circle)
        
        # Create separate GeoDataFrame for boundaries
        boundary_gdf = gdf.copy()
        boundary_gdf.geometry = boundary_geometries
        
        # Round numerical columns for cleaner output
        numerical_cols = gdf.select_dtypes(include=[np.number]).columns
        gdf[numerical_cols] = gdf[numerical_cols].round(2)
        boundary_gdf[numerical_cols] = boundary_gdf[numerical_cols].round(2)
        
        # Save point-based GeoJSON (Core Deliverable 2)
        geojson_file = self.analysis_dir / f"Team_{self.team_number}_SolarPotential.geojson"
        gdf.to_file(geojson_file, driver='GeoJSON')
        
        # Save boundary-based GeoJSON for mapping
        boundary_file = self.analysis_dir / f"Team_{self.team_number}_SolarPotential_Boundaries.geojson"
        boundary_gdf.to_file(boundary_file, driver='GeoJSON')
        
        print(f"   ✅ GeoJSON datasets created:")
        print(f"      📍 Point data: {geojson_file.name}")
        print(f"      🗺️ Boundary data: {boundary_file.name}")
        print(f"   📊 Features: {len(gdf)}")
        print(f"   📈 Attributes: {len(gdf.columns)}")
        
        return gdf, boundary_gdf
    
    def perform_zonal_analysis(self, detailed_df):
        """
        Perform zonal analysis and hotspot identification
        Following DeepSeek methodology for district-level aggregation
        """
        print(f"\n🔥 PERFORMING ZONAL ANALYSIS AND HOTSPOT IDENTIFICATION...")
        
        # Create zone-level aggregation (state/district level)
        zone_analysis = detailed_df.groupby('city').agg({
            'total_solar_capacity_mw': 'sum',
            'total_annual_generation_mwh': 'sum',
            'annual_co2_avoided_tons': 'sum',
            'total_rooftop_km2': 'sum',
            'building_count': 'sum',
            'daily_solar_kwh_m2': 'mean',
            'trees_equivalent': 'sum',
            'cars_off_road_equivalent': 'sum'
        }).round(2)
        
        # Add zone classifications
        zone_analysis['hotspot_category'] = pd.cut(
            zone_analysis['total_solar_capacity_mw'],
            bins=[0, 500, 2000, 5000, float('inf')],
            labels=['Low', 'Medium', 'High', 'Very High']
        )
        
        # Calculate zone rankings
        zone_analysis['capacity_zone_rank'] = zone_analysis['total_solar_capacity_mw'].rank(method='dense', ascending=False).astype(int)
        zone_analysis['efficiency_index'] = (zone_analysis['total_annual_generation_mwh'] / zone_analysis['total_solar_capacity_mw']).round(3)
        
        # Identify top performing zones
        top_capacity = zone_analysis.nlargest(3, 'total_solar_capacity_mw')
        top_generation = zone_analysis.nlargest(3, 'total_annual_generation_mwh')
        top_co2_savings = zone_analysis.nlargest(3, 'annual_co2_avoided_tons')
        
        print(f"   🏆 TOP CAPACITY ZONES:")
        for city in top_capacity.index:
            print(f"      {city}: {top_capacity.loc[city, 'total_solar_capacity_mw']:.0f} MW")
        
        print(f"   ⚡ TOP GENERATION ZONES:")
        for city in top_generation.index:
            print(f"      {city}: {top_generation.loc[city, 'total_annual_generation_mwh']:.0f} MWh/year")
        
        # Save zonal analysis
        zone_file = self.analysis_dir / f"Team_{self.team_number}_Zonal_Analysis.csv"
        zone_analysis.to_csv(zone_file)
        
        # Create hotspot summary
        hotspot_summary = {
            'analysis_date': datetime.now().isoformat(),
            'total_zones_analyzed': len(zone_analysis),
            'hotspot_distribution': zone_analysis['hotspot_category'].value_counts().to_dict(),
            'top_capacity_cities': top_capacity.index.tolist(),
            'top_generation_cities': top_generation.index.tolist(),
            'regional_totals': {
                'total_capacity_mw': float(zone_analysis['total_solar_capacity_mw'].sum()),
                'total_generation_mwh': float(zone_analysis['total_annual_generation_mwh'].sum()),
                'total_co2_avoided_tons': float(zone_analysis['annual_co2_avoided_tons'].sum()),
                'total_rooftop_area_km2': float(zone_analysis['total_rooftop_km2'].sum())
            }
        }
        
        hotspot_file = self.analysis_dir / f"Team_{self.team_number}_Hotspot_Analysis.json"
        with open(hotspot_file, 'w') as f:
            json.dump(hotspot_summary, f, indent=4)
        
        print(f"   ✅ Zonal analysis completed: {zone_file.name}")
        print(f"   🔥 Hotspot summary: {hotspot_file.name}")
        
        return zone_analysis, hotspot_summary
    
    def create_methodology_documentation(self, detailed_df):
        """
        Create comprehensive methodology documentation
        """
        print(f"\n📚 CREATING METHODOLOGY DOCUMENTATION...")
        
        methodology_doc = {
            'project_title': 'Delhi NCR Rooftop Solar Potential Mapping',
            'team_number': self.team_number,
            'analysis_date': datetime.now().isoformat(),
            'core_formula': {
                'formula': 'Solar Energy Potential (kWh/year) = Solar Irradiation (kWh/m²/day) × Rooftop Area (m²) × Panel Efficiency × Performance Ratio × 365',
                'components': {
                    'solar_irradiation': 'NASA POWER ALLSKY_SFC_SW_DWN parameter',
                    'rooftop_area': 'OSM building footprints with 70% usable factor',
                    'panel_efficiency': f"{self.mnre_formula_params['panel_efficiency']*100}% (MNRE standard)",
                    'performance_ratio': 'Building type specific (75%-80%)',
                    'annual_factor': '365 days per year'
                }
            },
            'mnre_parameters': self.mnre_formula_params,
            'calculation_methodology': {
                'step_1': 'Load cleaned solar irradiation and building data',
                'step_2': 'Distribute rooftop area by building type (70% residential, 20% commercial, 10% industrial)',
                'step_3': 'Apply MNRE formula separately for each building type',
                'step_4': 'Aggregate total potential and calculate environmental impact',
                'step_5': 'Create geospatial dataset and perform zonal analysis'
            },
            'performance_ratios_applied': {
                'residential': f"{self.mnre_formula_params['performance_ratio_residential']*100}%",
                'commercial': f"{self.mnre_formula_params['performance_ratio_commercial']*100}%", 
                'industrial': f"{self.mnre_formula_params['performance_ratio_industrial']*100}%"
            },
            'environmental_calculations': {
                'co2_emissions': f"{self.mnre_formula_params['co2_emission_factor']} kg CO₂/kWh (Indian grid average)",
                'coal_displacement': f"{self.mnre_formula_params['coal_displacement_factor']} kg coal/kWh",
                'tree_equivalency': '22.7 kg CO₂ sequestered per tree per year',
                'car_equivalency': '4.6 tons CO₂ emitted per car per year'
            },
            'data_sources_validation': {
                'nasa_power': 'Multi-year averages (2018-2023) for robust estimates',
                'building_data': 'OpenStreetMap with synthetic validation',
                'mnre_standards': 'Official MNRE guidelines for Indian conditions',
                'spatial_accuracy': 'City-level analysis with coordinate validation'
            },
            'limitations_assumptions': {
                'roof_orientation': 'Assumed optimal south-facing orientation',
                'shading_effects': 'Included in performance ratio calculations',
                'technology_type': 'Standard crystalline silicon panels assumed',
                'maintenance_losses': 'Included in 18-25% total system losses',
                'policy_framework': 'Current net metering and regulatory environment'
            },
            'results_summary': {
                'cities_analyzed': len(detailed_df),
                'total_capacity_potential_mw': float(detailed_df['total_solar_capacity_mw'].sum()),
                'total_annual_generation_mwh': float(detailed_df['total_annual_generation_mwh'].sum()),
                'total_co2_avoided_tons': float(detailed_df['annual_co2_avoided_tons'].sum()),
                'highest_potential_city': detailed_df.loc[detailed_df['total_solar_capacity_mw'].idxmax(), 'city'],
                'average_solar_irradiation': float(detailed_df['daily_solar_kwh_m2'].mean())
            }
        }
        
        methodology_file = self.analysis_dir / f"Team_{self.team_number}_Methodology.json"
        with open(methodology_file, 'w') as f:
            json.dump(methodology_doc, f, indent=4)
        
        print(f"   ✅ Methodology documentation: {methodology_file.name}")
        return methodology_doc
    
    def run_complete_analysis(self):
        """
        Execute complete solar potential analysis pipeline
        """
        print("="*80)
        print("⚡ DELHI NCR SOLAR POTENTIAL ANALYSIS AND GEOSPATIAL PROCESSING")
        print("="*80)
        
        start_time = datetime.now()
        
        # Phase 3.1: Load cleaned data
        cleaned_data = self.load_cleaned_data()
        if cleaned_data is None:
            print("❌ Cannot proceed without cleaned data")
            return None
        
        # Phase 3.2: Calculate detailed solar potential using MNRE formula
        detailed_results = self.calculate_detailed_solar_potential(cleaned_data)
        
        # Phase 3.3: Create geospatial dataset (Core Deliverable 2)
        point_gdf, boundary_gdf = self.create_geospatial_dataset(detailed_results)
        
        # Phase 3.4: Perform zonal analysis and hotspot identification
        zone_analysis, hotspot_summary = self.perform_zonal_analysis(detailed_results)
        
        # Phase 3.5: Create methodology documentation
        methodology = self.create_methodology_documentation(detailed_results)
        
        # Save detailed results
        results_file = self.analysis_dir / f"Team_{self.team_number}_Detailed_Solar_Analysis.csv"
        detailed_results.to_csv(results_file, index=False)
        
        # Summary
        end_time = datetime.now()
        duration = end_time - start_time
        
        print(f"\n" + "="*80)
        print(f"✅ SOLAR POTENTIAL ANALYSIS COMPLETED")
        print(f"="*80)
        print(f"⏱️ Analysis Time: {duration}")
        print(f"📊 Cities Analyzed: {len(detailed_results)}")
        print(f"🎯 Core Deliverable 2: Team_{self.team_number}_SolarPotential.geojson")
        
        print(f"\n📈 DELHI NCR SOLAR POTENTIAL SUMMARY:")
        print(f"   🔋 Total Capacity: {detailed_results['total_solar_capacity_mw'].sum():.0f} MW")
        print(f"   ⚡ Annual Generation: {detailed_results['total_annual_generation_mwh'].sum():.0f} MWh")
        print(f"   🌱 CO₂ Avoided: {detailed_results['annual_co2_avoided_tons'].sum():.0f} tons/year")
        print(f"   🚗 Cars Off Road: {detailed_results['cars_off_road_equivalent'].sum():.0f} equivalent")
        print(f"   🌳 Trees Planted: {detailed_results['trees_equivalent'].sum():.0f} equivalent")
        
        print(f"\n🏆 TOP PERFORMING CITY:")
        top_city = detailed_results.loc[detailed_results['total_solar_capacity_mw'].idxmax()]
        print(f"   🏙️ {top_city['city']}: {top_city['total_solar_capacity_mw']:.0f} MW capacity")
        
        print(f"\n🎯 NEXT STEP: Run Phase 4 (Visualization Generation)")
        
        return {
            'detailed_results': detailed_results,
            'point_geojson': point_gdf,
            'boundary_geojson': boundary_gdf,
            'zone_analysis': zone_analysis,
            'hotspot_summary': hotspot_summary,
            'methodology': methodology,
            'duration': duration
        }

def main():
    """Main execution function"""
    # Initialize solar potential analyzer
    analyzer = SolarPotentialAnalyzer(team_number="01")
    
    # Run complete analysis
    results = analyzer.run_complete_analysis()
    
    return results

if __name__ == "__main__":
    results = main()