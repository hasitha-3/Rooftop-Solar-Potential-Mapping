"""
DELHI NCR ROOFTOP SOLAR POTENTIAL MAPPING PROJECT
Phase 4: Data Visualization and Mapping

Domain-Specific: Interactive Maps & Policy Visualizations
Following DeepSeek methodology for comprehensive visual analysis

This script creates comprehensive visualizations including:
1. Solar irradiation heatmaps
2. Hotspot identification maps
3. CO₂ emissions and environmental impact visualization
4. Capacity vs Generation scatter analysis
5. Policy recommendation charts
6. Interactive dashboard components
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
import folium
from folium import plugins
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as pyo
from pathlib import Path
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')

# Set high-quality plotting parameters
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 9

class SolarVisualizationSuite:
    def __init__(self, team_number="01"):
        self.team_number = team_number
        self.project_dir = Path(__file__).parent.parent
        
        # Define directories
        self.analysis_dir = self.project_dir / "04_Maps_Visualizations"
        self.cleaned_data_dir = self.project_dir / "02_Cleaned_Data"
        self.docs_dir = self.project_dir / "06_Documentation"
        
        # Visualization subdirectories
        self.maps_dir = self.analysis_dir / "Maps"
        self.charts_dir = self.analysis_dir / "Charts"
        self.interactive_dir = self.analysis_dir / "Interactive"
        
        # Create visualization directories
        for directory in [self.maps_dir, self.charts_dir, self.interactive_dir]:
            directory.mkdir(parents=True, exist_ok=True)
        
        # Color schemes for consistency
        self.color_schemes = {
            'solar_potential': ['#FFF3B0', '#FFCB69', '#FFAD05', '#FF8500', '#FF6B35', '#C73E1D'],
            'environmental': ['#90EE90', '#32CD32', '#228B22', '#006400', '#004d00'],
            'capacity': ['#E3F2FD', '#BBDEFB', '#90CAF9', '#42A5F5', '#1976D2', '#0D47A1'],
            'delhi_ncr': ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
        }
        
        print(f"🎨 Delhi NCR Solar Visualization Suite Initialized")
        print(f"📊 Team: {self.team_number}")
        print(f"🗂️ Visualization directories created")
        
    def load_analysis_results(self):
        """Load all analysis results for visualization"""
        print(f"\n📂 LOADING ANALYSIS RESULTS...")
        
        # Load detailed analysis results
        detailed_file = self.analysis_dir / f"Team_{self.team_number}_Detailed_Solar_Analysis.csv"
        geojson_file = self.analysis_dir / f"Team_{self.team_number}_SolarPotential.geojson"
        zonal_file = self.analysis_dir / f"Team_{self.team_number}_Zonal_Analysis.csv"
        hotspot_file = self.analysis_dir / f"Team_{self.team_number}_Hotspot_Analysis.json"
        
        data = {}
        
        try:
            # Load detailed results
            if detailed_file.exists():
                data['detailed'] = pd.read_csv(detailed_file)
                print(f"   ✅ Detailed analysis: {len(data['detailed'])} cities")
            
            # Load GeoJSON
            if geojson_file.exists():
                data['geojson'] = gpd.read_file(geojson_file)
                print(f"   ✅ Geospatial data: {len(data['geojson'])} features")
            
            # Load zonal analysis
            if zonal_file.exists():
                data['zonal'] = pd.read_csv(zonal_file, index_col=0)
                print(f"   ✅ Zonal analysis: {len(data['zonal'])} zones")
            
            # Load hotspot analysis
            if hotspot_file.exists():
                with open(hotspot_file, 'r') as f:
                    data['hotspots'] = json.load(f)
                print(f"   ✅ Hotspot analysis loaded")
            
            return data
            
        except Exception as e:
            print(f"   ❌ Error loading analysis results: {e}")
            return None
    
    def create_solar_irradiation_maps(self, data):
        """Create comprehensive solar irradiation mapping"""
        print(f"\n🗺️ CREATING SOLAR IRRADIATION MAPS...")
        
        if 'geojson' not in data:
            print("   ❌ GeoJSON data not available")
            return
        
        gdf = data['geojson']
        
        # 1. Interactive Folium Map
        center_lat = gdf['latitude_first'].mean()
        center_lon = gdf['longitude_first'].mean()
        
        # Create base map
        solar_map = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=10,
            tiles='OpenStreetMap'
        )
        
        # Add custom tile layers
        folium.TileLayer(
            tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri',
            name='Satellite'
        ).add_to(solar_map)
        
        # Create color mapping for solar irradiation
        min_solar = gdf['daily_solar_kwh_m2'].min()
        max_solar = gdf['daily_solar_kwh_m2'].max()
        
        # Add solar irradiation markers
        for _, row in gdf.iterrows():
            # Color based on solar potential
            solar_intensity = (row['daily_solar_kwh_m2'] - min_solar) / (max_solar - min_solar)
            color = plt.cm.YlOrRd(solar_intensity)
            color_hex = '#{:02x}{:02x}{:02x}'.format(int(color[0]*255), int(color[1]*255), int(color[2]*255))
            
            popup_html = f"""
            <div style='font-family: Arial; width: 300px;'>
                <h4 style='color: #2E8B57;'>{row['city']}</h4>
                <hr>
                <b>☀️ Solar Irradiation:</b> {row['daily_solar_kwh_m2']:.2f} kWh/m²/day<br>
                <b>🔋 Solar Capacity:</b> {row['total_solar_capacity_mw']:.0f} MW<br>
                <b>⚡ Annual Generation:</b> {row['total_annual_generation_mwh']:.0f} MWh<br>
                <b>🌱 CO₂ Avoided:</b> {row['annual_co2_avoided_tons']:.0f} tons/year<br>
                <b>🏢 Building Count:</b> {row['building_count']:,.0f}<br>
                <b>📏 Rooftop Area:</b> {row['total_rooftop_km2']:.2f} km²<br>
            </div>
            """
            
            folium.CircleMarker(
                location=[row['latitude_first'], row['longitude_first']],
                radius=15 + (row['total_solar_capacity_mw'] / 1000),  # Size based on capacity
                popup=folium.Popup(popup_html, max_width=350),
                tooltip=f"{row['city']}: {row['daily_solar_kwh_m2']:.2f} kWh/m²/day",
                color='darkred',
                fillColor=color_hex,
                fillOpacity=0.7,
                weight=2
            ).add_to(solar_map)
        
        # Add heat map layer
        heat_data = [[row['latitude_first'], row['longitude_first'], row['daily_solar_kwh_m2']] 
                    for _, row in gdf.iterrows()]
        
        heatmap = plugins.HeatMap(
            heat_data,
            name='Solar Irradiation Heatmap',
            radius=50,
            blur=35,
            gradient={0.2: 'blue', 0.4: 'lime', 0.6: 'orange', 1: 'red'}
        )
        heatmap.add_to(solar_map)
        
        # Add layer control
        folium.LayerControl().add_to(solar_map)
        
        # Add legend
        legend_html = '''
        <div style="position: fixed; bottom: 50px; left: 50px; width: 200px; height: 120px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:12px; padding: 10px">
            <h4 style="margin:0; color: #2E8B57;">Solar Irradiation Legend</h4>
            <hr style="margin: 5px 0;">
            <p><span style="color: #FF0000;">●</span> High: >5.5 kWh/m²/day</p>
            <p><span style="color: #FFA500;">●</span> Medium: 4.5-5.5 kWh/m²/day</p>
            <p><span style="color: #0000FF;">●</span> Low: <4.5 kWh/m²/day</p>
        </div>
        '''
        solar_map.get_root().html.add_child(folium.Element(legend_html))
        
        # Save interactive map
        map_file = self.maps_dir / f"Team_{self.team_number}_Solar_Irradiation_Map.html"
        solar_map.save(map_file)
        
        # 2. Static matplotlib choropleth
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Delhi NCR Solar Potential Analysis Dashboard', fontsize=16, fontweight='bold')
        
        # Solar irradiation scatter plot
        scatter = ax1.scatter(gdf['longitude_first'], gdf['latitude_first'], 
                           c=gdf['daily_solar_kwh_m2'], 
                           s=gdf['total_solar_capacity_mw']/20, 
                           cmap='YlOrRd', alpha=0.7, edgecolors='black')
        ax1.set_title('Solar Irradiation Distribution\n(Size = Capacity, Color = Irradiation)')
        ax1.set_xlabel('Longitude')
        ax1.set_ylabel('Latitude')
        
        # Add city labels
        for _, row in gdf.iterrows():
            ax1.annotate(row['city'], (row['longitude_first'], row['latitude_first']), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8, 
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
        
        plt.colorbar(scatter, ax=ax1, label='Solar Irradiation (kWh/m²/day)')
        
        # Capacity by city
        cities = gdf['city'].tolist()
        capacities = gdf['total_solar_capacity_mw'].tolist()
        bars = ax2.bar(cities, capacities, color=self.color_schemes['capacity'][:len(cities)])
        ax2.set_title('Solar Capacity Potential by City')
        ax2.set_ylabel('Capacity (MW)')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, capacity in zip(bars, capacities):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, 
                    f'{capacity:.0f}', ha='center', va='bottom', fontweight='bold')
        
        # Environmental impact
        co2_avoided = gdf['annual_co2_avoided_tons'].tolist()
        ax3.pie(co2_avoided, labels=cities, autopct='%1.1f%%', 
               colors=self.color_schemes['environmental'][:len(cities)])
        ax3.set_title('CO₂ Emissions Avoided Distribution')
        
        # Generation vs Capacity efficiency
        efficiency = (gdf['total_annual_generation_mwh'] / gdf['total_solar_capacity_mw']).tolist()
        bars = ax4.barh(cities, efficiency, color=self.color_schemes['solar_potential'][:len(cities)])
        ax4.set_title('Generation Efficiency (MWh/MW capacity)')
        ax4.set_xlabel('Efficiency Ratio')
        
        plt.tight_layout()
        
        # Save static dashboard
        dashboard_file = self.charts_dir / f"Team_{self.team_number}_Solar_Dashboard.png"
        plt.savefig(dashboard_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Interactive map: {map_file.name}")
        print(f"   ✅ Static dashboard: {dashboard_file.name}")
        
    def create_hotspot_analysis_charts(self, data):
        """Create hotspot identification and ranking visualizations"""
        print(f"\n🔥 CREATING HOTSPOT ANALYSIS CHARTS...")
        
        if 'zonal' not in data or 'detailed' not in data:
            print("   ❌ Zonal or detailed data not available")
            return
        
        df = data['detailed']
        zonal_df = data['zonal']
        
        # Create comprehensive hotspot analysis
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Capacity Hotspot Ranking', 'Generation vs CO₂ Savings', 
                           'Solar Resource Quality Index', 'Multi-Criteria Performance'),
            specs=[[{"secondary_y": False}, {"secondary_y": True}],
                   [{"secondary_y": False}, {"type": "polar"}]]
        )
        
        # 1. Capacity ranking with bars
        cities = df['city'].tolist()
        capacities = df['total_solar_capacity_mw'].tolist()
        colors = ['#FF6B35' if cap == max(capacities) else '#4ECDC4' for cap in capacities]
        
        fig.add_trace(
            go.Bar(x=cities, y=capacities, name='Capacity (MW)', 
                  marker_color=colors, text=[f'{c:.0f} MW' for c in capacities],
                  textposition='outside'),
            row=1, col=1
        )
        
        # 2. Generation vs CO₂ savings scatter
        fig.add_trace(
            go.Scatter(x=df['total_annual_generation_mwh'], 
                      y=df['annual_co2_avoided_tons'],
                      mode='markers+text',
                      text=df['city'],
                      textposition="top center",
                      marker=dict(size=df['total_solar_capacity_mw']/100, 
                                opacity=0.7, color=df['daily_solar_kwh_m2'], 
                                colorscale='Viridis', showscale=True,
                                colorbar=dict(title="Solar Irradiation")),
                      name='Generation vs CO₂'),
            row=1, col=2
        )
        
        # 3. Solar resource quality index (normalized metrics)
        normalized_irradiation = df['daily_solar_kwh_m2'] / df['daily_solar_kwh_m2'].max()
        normalized_capacity = df['total_solar_capacity_mw'] / df['total_solar_capacity_mw'].max()
        normalized_efficiency = (df['energy_density_kwh_per_m2'] / df['energy_density_kwh_per_m2'].max())
        
        fig.add_trace(
            go.Scatter(x=cities, y=normalized_irradiation, name='Irradiation Index',
                      line=dict(color='orange', width=3), mode='lines+markers'),
            row=2, col=1
        )
        fig.add_trace(
            go.Scatter(x=cities, y=normalized_capacity, name='Capacity Index',
                      line=dict(color='blue', width=3), mode='lines+markers'),
            row=2, col=1
        )
        fig.add_trace(
            go.Scatter(x=cities, y=normalized_efficiency, name='Efficiency Index',
                      line=dict(color='green', width=3), mode='lines+markers'),
            row=2, col=1
        )
        
        # 4. Radar chart for multi-criteria analysis
        criteria = ['Capacity', 'Generation', 'CO₂ Savings', 'Efficiency', 'Resource Quality']
        
        for i, city in enumerate(cities):
            city_data = df[df['city'] == city].iloc[0]
            
            # Normalize all metrics to 0-1 scale
            values = [
                city_data['total_solar_capacity_mw'] / df['total_solar_capacity_mw'].max(),
                city_data['total_annual_generation_mwh'] / df['total_annual_generation_mwh'].max(),
                city_data['annual_co2_avoided_tons'] / df['annual_co2_avoided_tons'].max(),
                city_data['energy_density_kwh_per_m2'] / df['energy_density_kwh_per_m2'].max(),
                city_data['daily_solar_kwh_m2'] / df['daily_solar_kwh_m2'].max()
            ]
            
            fig.add_trace(
                go.Scatterpolar(r=values, theta=criteria, fill='toself',
                               name=city, opacity=0.6),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            height=800,
            title_text=f"Delhi NCR Solar Hotspot Analysis - Team {self.team_number}",
            title_x=0.5,
            showlegend=True
        )
        
        fig.update_xaxes(title_text="City", row=1, col=1)
        fig.update_yaxes(title_text="Capacity (MW)", row=1, col=1)
        
        fig.update_xaxes(title_text="Annual Generation (MWh)", row=1, col=2)
        fig.update_yaxes(title_text="CO₂ Avoided (tons/year)", row=1, col=2)
        
        fig.update_xaxes(title_text="City", row=2, col=1)
        fig.update_yaxes(title_text="Normalized Index (0-1)", row=2, col=1)
        
        # Save interactive hotspot analysis
        hotspot_file = self.interactive_dir / f"Team_{self.team_number}_Hotspot_Analysis.html"
        pyo.plot(fig, filename=str(hotspot_file), auto_open=False)
        
        print(f"   ✅ Interactive hotspot analysis: {hotspot_file.name}")
        
    def create_environmental_impact_visualization(self, data):
        """Create comprehensive environmental impact visualizations"""
        print(f"\n🌱 CREATING ENVIRONMENTAL IMPACT VISUALIZATIONS...")
        
        if 'detailed' not in data:
            print("   ❌ Detailed data not available")
            return
        
        df = data['detailed']
        
        # Create environmental dashboard
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Environmental Impact Assessment - Delhi NCR Solar Potential', 
                     fontsize=16, fontweight='bold')
        
        # 1. CO₂ Emissions Avoided by City
        cities = df['city'].tolist()
        co2_avoided = df['annual_co2_avoided_tons'].tolist()
        
        bars = ax1.bar(cities, co2_avoided, color=self.color_schemes['environmental'][:len(cities)])
        ax1.set_title('Annual CO₂ Emissions Avoided by City')
        ax1.set_ylabel('CO₂ Avoided (tons/year)')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, co2 in zip(bars, co2_avoided):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(co2_avoided)*0.01, 
                    f'{co2:,.0f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. Trees Equivalent Visualization
        trees = df['trees_equivalent'].tolist()
        ax2.barh(cities, trees, color='forestgreen')
        ax2.set_title('Equivalent Trees Planted (CO₂ Sequestration)')
        ax2.set_xlabel('Number of Trees Equivalent')
        
        # Add value labels
        for i, (city, tree_count) in enumerate(zip(cities, trees)):
            ax2.text(tree_count + max(trees)*0.01, i, f'{tree_count:,.0f}', 
                    va='center', ha='left', fontweight='bold')
        
        # 3. Cars Off Road Equivalent
        cars = df['cars_off_road_equivalent'].tolist()
        wedges, texts, autotexts = ax3.pie(cars, labels=cities, autopct='%1.1f%%',
                                          colors=self.color_schemes['delhi_ncr'][:len(cities)])
        ax3.set_title('Cars Off Road Equivalent Distribution\n(Total: {:,.0f} cars)'.format(sum(cars)))
        
        # 4. Coal Displacement Analysis
        coal_displaced = df['coal_displaced_tons_per_year'].tolist()
        
        # Create stacked bar chart showing cumulative impact
        cumulative_coal = np.cumsum(coal_displaced)
        bars = ax4.bar(cities, coal_displaced, color='saddlebrown', alpha=0.7, label='Individual')
        
        # Add cumulative line
        ax4_twin = ax4.twinx()
        line = ax4_twin.plot(cities, cumulative_coal, color='red', marker='o', 
                            linewidth=3, markersize=8, label='Cumulative')
        ax4_twin.set_ylabel('Cumulative Coal Displaced (tons)', color='red')
        ax4_twin.tick_params(axis='y', labelcolor='red')
        
        ax4.set_title('Coal Displacement Analysis')
        ax4.set_ylabel('Coal Displaced (tons/year)')
        ax4.tick_params(axis='x', rotation=45)
        ax4.legend(loc='upper left')
        ax4_twin.legend(loc='upper right')
        
        plt.tight_layout()
        
        # Save environmental dashboard
        env_file = self.charts_dir / f"Team_{self.team_number}_Environmental_Impact.png"
        plt.savefig(env_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create summary statistics table
        env_summary = {
            'Total CO₂ Avoided (tons/year)': f"{df['annual_co2_avoided_tons'].sum():,.0f}",
            'Total Trees Equivalent': f"{df['trees_equivalent'].sum():,.0f}",
            'Total Cars Off Road': f"{df['cars_off_road_equivalent'].sum():,.0f}",
            'Total Coal Displaced (tons/year)': f"{df['coal_displaced_tons_per_year'].sum():,.0f}",
            'Average CO₂ per MW capacity': f"{(df['annual_co2_avoided_tons'].sum() / df['total_solar_capacity_mw'].sum()):,.1f}",
            'Environmental Impact Score': f"{df['annual_co2_avoided_tons'].sum() / 1000:.1f}"  # Score out of tons/1000
        }
        
        # Save environmental summary
        summary_file = self.charts_dir / f"Team_{self.team_number}_Environmental_Summary.json"
        with open(summary_file, 'w') as f:
            json.dump(env_summary, f, indent=4)
        
        print(f"   ✅ Environmental dashboard: {env_file.name}")
        print(f"   ✅ Environmental summary: {summary_file.name}")
        
    def create_policy_recommendation_charts(self, data):
        """Create policy and planning recommendation visualizations"""
        print(f"\n📋 CREATING POLICY RECOMMENDATION CHARTS...")
        
        if 'detailed' not in data:
            print("   ❌ Detailed data not available")
            return
        
        df = data['detailed']
        
        # Create policy dashboard using plotly
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Investment Priority Matrix', 'Implementation Timeline Suggestions',
                           'Policy Impact Scenarios', 'ROI and Payback Analysis'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": True}, {"secondary_y": False}]]
        )
        
        cities = df['city'].tolist()
        
        # 1. Investment Priority Matrix (Capacity vs ROI potential)
        capacity = df['total_solar_capacity_mw'].tolist()
        # Estimate ROI based on generation and capacity (simplified)
        estimated_roi = [(gen/cap)*100 if cap > 0 else 0 for gen, cap in 
                        zip(df['total_annual_generation_mwh'], df['total_solar_capacity_mw'])]
        
        fig.add_trace(
            go.Scatter(x=capacity, y=estimated_roi, mode='markers+text',
                      text=cities, textposition="top center",
                      marker=dict(size=df['annual_co2_avoided_tons']/1000, 
                                opacity=0.7, color=df['daily_solar_kwh_m2'],
                                colorscale='RdYlBu', showscale=True,
                                colorbar=dict(title="Solar Resource", x=0.45)),
                      name='Investment Priority'),
            row=1, col=1
        )
        
        # 2. Implementation phases (suggested timeline based on capacity and readiness)
        implementation_phases = []
        for _, row in df.iterrows():
            if row['total_solar_capacity_mw'] > 3000:
                phase = 1  # High priority
            elif row['total_solar_capacity_mw'] > 1500:
                phase = 2  # Medium priority
            else:
                phase = 3  # Lower priority
            implementation_phases.append(phase)
        
        phase_colors = ['#FF6B35', '#4ECDC4', '#45B7D1']
        colors = [phase_colors[p-1] for p in implementation_phases]
        
        fig.add_trace(
            go.Bar(x=cities, y=capacity, name='Capacity by Phase',
                  marker_color=colors,
                  text=[f'Phase {p}' for p in implementation_phases],
                  textposition='outside'),
            row=1, col=2
        )
        
        # 3. Policy scenario impact modeling
        scenarios = ['Conservative (50%)', 'Moderate (70%)', 'Aggressive (90%)']
        scenario_multipliers = [0.5, 0.7, 0.9]
        
        for i, (scenario, mult) in enumerate(zip(scenarios, scenario_multipliers)):
            scenario_generation = [gen * mult for gen in df['total_annual_generation_mwh']]
            fig.add_trace(
                go.Scatter(x=cities, y=scenario_generation, name=scenario,
                          mode='lines+markers', line=dict(width=3)),
                row=2, col=1
            )
        
        # 4. Economic indicators
        # Estimated capital cost (₹7 crore per MW for rooftop solar in India)
        capital_cost_cr = [cap * 7 for cap in capacity]  # Crores
        
        fig.add_trace(
            go.Bar(x=cities, y=capital_cost_cr, name='Capital Cost (₹Cr)',
                  marker_color='lightcoral', opacity=0.7),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=800,
            title_text=f"Policy Planning Dashboard - Delhi NCR Solar Development - Team {self.team_number}",
            title_x=0.5,
            showlegend=True
        )
        
        fig.update_xaxes(title_text="Capacity (MW)", row=1, col=1)
        fig.update_yaxes(title_text="Estimated ROI (%)", row=1, col=1)
        
        fig.update_xaxes(title_text="City", row=1, col=2)
        fig.update_yaxes(title_text="Capacity (MW)", row=1, col=2)
        
        fig.update_xaxes(title_text="City", row=2, col=1)
        fig.update_yaxes(title_text="Generation (MWh/year)", row=2, col=1)
        
        fig.update_xaxes(title_text="City", row=2, col=2)
        fig.update_yaxes(title_text="Capital Cost (₹ Crores)", row=2, col=2)
        
        # Save policy dashboard
        policy_file = self.interactive_dir / f"Team_{self.team_number}_Policy_Dashboard.html"
        pyo.plot(fig, filename=str(policy_file), auto_open=False)
        
        # Create policy recommendations summary
        policy_recommendations = {
            'high_priority_cities': df.nlargest(2, 'total_solar_capacity_mw')['city'].tolist(),
            'quick_wins': df.nlargest(2, 'energy_density_kwh_per_m2')['city'].tolist(),
            'total_investment_required_cr': sum(capital_cost_cr),
            'phase_1_cities': [cities[i] for i, p in enumerate(implementation_phases) if p == 1],
            'phase_2_cities': [cities[i] for i, p in enumerate(implementation_phases) if p == 2],
            'phase_3_cities': [cities[i] for i, p in enumerate(implementation_phases) if p == 3],
            'key_recommendations': [
                'Prioritize Delhi and Gurugram for immediate large-scale deployment',
                'Establish dedicated solar parks in high-potential zones',
                'Implement tiered subsidy structure based on city rankings',
                'Focus on commercial and industrial rooftops for maximum impact',
                'Develop grid integration infrastructure in Phase 1 cities first'
            ]
        }
        
        recommendations_file = self.charts_dir / f"Team_{self.team_number}_Policy_Recommendations.json"
        with open(recommendations_file, 'w') as f:
            json.dump(policy_recommendations, f, indent=4)
        
        print(f"   ✅ Policy dashboard: {policy_file.name}")
        print(f"   ✅ Policy recommendations: {recommendations_file.name}")
        
    def create_comprehensive_summary(self, data):
        """Create final comprehensive visualization summary"""
        print(f"\n📊 CREATING COMPREHENSIVE SUMMARY...")
        
        if 'detailed' not in data:
            print("   ❌ Detailed data not available")
            return
        
        df = data['detailed']
        
        # Create executive summary infographic
        fig, ((ax1, ax2, ax3), (ax4, ax5, ax6)) = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Delhi NCR Rooftop Solar Potential - Executive Summary Dashboard', 
                     fontsize=20, fontweight='bold', y=0.95)
        
        # Key metrics
        total_capacity = df['total_solar_capacity_mw'].sum()
        total_generation = df['total_annual_generation_mwh'].sum()
        total_co2_avoided = df['annual_co2_avoided_tons'].sum()
        
        # 1. Key Numbers Display
        ax1.text(0.5, 0.7, f'{total_capacity:,.0f}', ha='center', va='center', 
                fontsize=48, fontweight='bold', color='#FF6B35', transform=ax1.transAxes)
        ax1.text(0.5, 0.5, 'MW Total', ha='center', va='center', 
                fontsize=16, transform=ax1.transAxes)
        ax1.text(0.5, 0.4, 'Solar Capacity', ha='center', va='center', 
                fontsize=16, transform=ax1.transAxes)
        ax1.text(0.5, 0.2, 'Potential', ha='center', va='center', 
                fontsize=16, fontweight='bold', transform=ax1.transAxes)
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.axis('off')
        
        # 2. Generation metric
        ax2.text(0.5, 0.7, f'{total_generation:,.0f}', ha='center', va='center', 
                fontsize=48, fontweight='bold', color='#4ECDC4', transform=ax2.transAxes)
        ax2.text(0.5, 0.5, 'MWh/year', ha='center', va='center', 
                fontsize=16, transform=ax2.transAxes)
        ax2.text(0.5, 0.4, 'Annual Generation', ha='center', va='center', 
                fontsize=16, transform=ax2.transAxes)
        ax2.text(0.5, 0.2, 'Potential', ha='center', va='center', 
                fontsize=16, fontweight='bold', transform=ax2.transAxes)
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis('off')
        
        # 3. Environmental impact
        ax3.text(0.5, 0.7, f'{total_co2_avoided:,.0f}', ha='center', va='center', 
                fontsize=48, fontweight='bold', color='#32CD32', transform=ax3.transAxes)
        ax3.text(0.5, 0.5, 'Tons CO₂', ha='center', va='center', 
                fontsize=16, transform=ax3.transAxes)
        ax3.text(0.5, 0.4, 'Avoided Annually', ha='center', va='center', 
                fontsize=16, transform=ax3.transAxes)
        ax3.text(0.5, 0.2, '🌱 Environmental Impact', ha='center', va='center', 
                fontsize=16, fontweight='bold', transform=ax3.transAxes)
        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        ax3.axis('off')
        
        # 4. City ranking
        cities = df['city'].tolist()
        capacities = df['total_solar_capacity_mw'].tolist()
        
        bars = ax4.barh(cities, capacities, color=self.color_schemes['capacity'][:len(cities)])
        ax4.set_title('Solar Capacity Ranking by City', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Capacity (MW)')
        
        for i, (bar, capacity) in enumerate(zip(bars, capacities)):
            ax4.text(capacity + max(capacities)*0.02, bar.get_y() + bar.get_height()/2, 
                    f'{capacity:.0f} MW', va='center', ha='left', fontweight='bold')
        
        # 5. Resource quality comparison
        irradiation = df['daily_solar_kwh_m2'].tolist()
        ax5.plot(cities, irradiation, 'o-', linewidth=3, markersize=10, color='orange')
        ax5.set_title('Solar Resource Quality', fontsize=14, fontweight='bold')
        ax5.set_ylabel('Solar Irradiation (kWh/m²/day)')
        ax5.tick_params(axis='x', rotation=45)
        ax5.grid(True, alpha=0.3)
        
        # Add value labels
        for city, irr in zip(cities, irradiation):
            ax5.annotate(f'{irr:.2f}', (city, irr), textcoords="offset points", 
                        xytext=(0,10), ha='center', fontweight='bold')
        
        # 6. Implementation roadmap
        phases_data = [
            ['Phase 1 (0-2 years)', 'High Priority', 2, '#FF6B35'],
            ['Phase 2 (2-4 years)', 'Medium Priority', 2, '#4ECDC4'],
            ['Phase 3 (4-6 years)', 'Lower Priority', 1, '#45B7D1']
        ]
        
        y_pos = [0, 1, 2]
        colors = [p[3] for p in phases_data]
        widths = [p[2] for p in phases_data]
        labels = [f"{p[0]}\n{p[1]}" for p in phases_data]
        
        bars = ax6.barh(y_pos, widths, color=colors, alpha=0.7, height=0.6)
        ax6.set_yticks(y_pos)
        ax6.set_yticklabels(labels)
        ax6.set_xlabel('Number of Cities')
        ax6.set_title('Implementation Roadmap', fontsize=14, fontweight='bold')
        ax6.set_xlim(0, 3)
        
        for i, (bar, width) in enumerate(zip(bars, widths)):
            ax6.text(width/2, bar.get_y() + bar.get_height()/2, 
                    f'{width} Cities', ha='center', va='center', fontweight='bold', color='white')
        
        plt.tight_layout()
        
        # Save comprehensive summary
        summary_file = self.charts_dir / f"Team_{self.team_number}_Executive_Summary.png"
        plt.savefig(summary_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Executive summary: {summary_file.name}")
        
    def run_complete_visualization_suite(self):
        """Execute complete visualization pipeline"""
        print("="*80)
        print("🎨 DELHI NCR SOLAR VISUALIZATION AND MAPPING SUITE")
        print("="*80)
        
        start_time = datetime.now()
        
        # Load all analysis results
        data = self.load_analysis_results()
        if not data:
            print("❌ Cannot proceed without analysis results")
            return None
        
        # Create all visualizations
        print(f"\n🎯 GENERATING COMPREHENSIVE VISUALIZATIONS...")
        
        # 1. Solar irradiation maps
        self.create_solar_irradiation_maps(data)
        
        # 2. Hotspot analysis charts
        self.create_hotspot_analysis_charts(data)
        
        # 3. Environmental impact visualization
        self.create_environmental_impact_visualization(data)
        
        # 4. Policy recommendation charts
        self.create_policy_recommendation_charts(data)
        
        # 5. Comprehensive summary
        self.create_comprehensive_summary(data)
        
        # Summary
        end_time = datetime.now()
        duration = end_time - start_time
        
        print(f"\n" + "="*80)
        print(f"✅ VISUALIZATION SUITE COMPLETED")
        print(f"="*80)
        print(f"⏱️ Processing Time: {duration}")
        print(f"📂 Maps Directory: {self.maps_dir}")
        print(f"📊 Charts Directory: {self.charts_dir}")
        print(f"🌐 Interactive Directory: {self.interactive_dir}")
        
        print(f"\n📈 VISUALIZATION DELIVERABLES:")
        print(f"   🗺️ Interactive Solar Map: Team_{self.team_number}_Solar_Irradiation_Map.html")
        print(f"   📊 Solar Dashboard: Team_{self.team_number}_Solar_Dashboard.png")
        print(f"   🔥 Hotspot Analysis: Team_{self.team_number}_Hotspot_Analysis.html")
        print(f"   🌱 Environmental Impact: Team_{self.team_number}_Environmental_Impact.png")
        print(f"   📋 Policy Dashboard: Team_{self.team_number}_Policy_Dashboard.html")
        print(f"   📊 Executive Summary: Team_{self.team_number}_Executive_Summary.png")
        
        print(f"\n🎯 NEXT STEP: Run Phase 5 (Report Generation)")
        
        return {
            'duration': duration,
            'maps_created': len(list(self.maps_dir.glob('*'))),
            'charts_created': len(list(self.charts_dir.glob('*'))),
            'interactive_created': len(list(self.interactive_dir.glob('*'))),
            'total_visualizations': len(list(self.analysis_dir.rglob('*.*')))
        }

def main():
    """Main execution function"""
    # Initialize visualization suite
    visualizer = SolarVisualizationSuite(team_number="01")
    
    # Run complete visualization pipeline
    results = visualizer.run_complete_visualization_suite()
    
    return results

if __name__ == "__main__":
    results = main()