import os
import pandas as pd
import google.genai as genai
from flask import Flask, render_template, request, jsonify, send_file, session
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from io import BytesIO
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json
from fpdf import FPDF

# Load environment variables
load_dotenv()

# Configure Gemini
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    print("ERROR: GEMINI_API_KEY not found in .env file!")
    print("Please create a .env file with: GEMINI_API_KEY=your_key_here")
else:
    print(f"API Key found: {API_KEY[:10]}...")
    print(f"Full API Key: {API_KEY}")
    # Initialize client with API key
    client = genai.Client(api_key=API_KEY)

    # List available models
    try:
        print("Listing available models...")
        models = client.list_models()
        for model in models:
            print(f"- {model.name}: {model.display_name}")
    except Exception as e:
        print(f"Error listing models: {e}")

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "ml-consultant-secret-key")
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def analyze_with_gemini(df, target_column, notes=""):
    """Analyze dataset using Gemini AI."""
    try:
        # Prepare data summary
        summary = {
            'rows': df.shape[0],
            'cols': df.shape[1],
            'target': target_column,
            'missing_values': int(df.isnull().sum().sum()),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'target_dtype': str(df[target_column].dtype) if target_column in df.columns else 'Not found',
            'target_unique': df[target_column].nunique() if target_column in df.columns else 0
        }
        
        # Prepare sample data (limit to 1000 characters)
        sample_data = df.head(5).to_string()
        if len(sample_data) > 1000:
            sample_data = sample_data[:1000] + "..."

        # Prepare statistical summary
        try:
            describe_data = df.describe(include='all').to_string()
            if len(describe_data) > 1500:
                describe_data = describe_data[:1500] + "..."
        except:
            describe_data = "Statistical summary not available for this dataset."

        # Create prompt
        prompt = f"""You are an expert Machine Learning Consultant. Analyze this dataset and provide professional recommendations.

DATASET SUMMARY:
- Rows: {summary['rows']}
- Columns: {summary['cols']}
- Target Variable: {summary['target']}
- Target Data Type: {summary['target_dtype']}
- Unique Values in Target: {summary['target_unique']}
- Missing Values: {summary['missing_values']}

SAMPLE DATA (first 5 rows):
{sample_data}

USER NOTES:
{notes if notes else "No additional notes provided."}

Provide a comprehensive analysis in markdown format with these sections:

# 🎯 Problem Classification
Determine if this is a classification, regression, clustering, or other ML problem.

# 📊 Data Quality Assessment
- Missing values analysis
- Data type issues
- Feature distributions

# 🤖 Model Recommendations
## Primary Model
- Best algorithm for this problem
- Why it's suitable
## Alternative Models"""
        
        # Generate response using the client
        response = client.models.generate_content(
            model="models/gemini-2.5-flash",
            contents=prompt
        )
        
        return response.text
        
    except Exception as e:
        error_str = str(e)

        # Check for specific API quota errors
        if "429" in error_str and "RESOURCE_EXHAUSTED" in error_str:
            error_msg = "# API Quota Exceeded\n\n"
            error_msg += "🚫 **Free Tier Limit Reached**\n\n"
            error_msg += "You've reached the daily limit of 20 requests for the Gemini API free tier.\n\n"
            error_msg += "**What this means:**\n"
            error_msg += "- You can make up to 20 AI analysis requests per day on the free plan\n"
            error_msg += "- The quota resets daily at midnight Pacific Time\n"
            error_msg += "- Each analysis request counts toward this limit\n\n"
            error_msg += "**Solutions:**\n"
            error_msg += "1. **Wait for quota reset** - Try again in a few hours\n"
            error_msg += "2. **Upgrade to paid plan** - Visit https://makersuite.google.com/app/apikey\n"
            error_msg += "3. **Use smaller datasets** - Reduce data size to potentially lower API usage\n"
            error_msg += "4. **Check usage** - Monitor at https://ai.dev/rate-limit\n\n"
            error_msg += "**Alternative approaches:**\n"
            error_msg += "- Try the visualization feature (uses less API quota)\n"
            error_msg += "- Use the data preview to understand your dataset first\n"
            error_msg += "- Consider batching multiple analyses into fewer requests\n\n"
            error_msg += "_Need more quota? Upgrade your Google AI Studio plan for higher limits._"
        else:
            error_msg = f"# Error in Analysis\n\nCould not generate analysis: {error_str}\n\n"
            error_msg += "**Possible solutions:**\n"
            error_msg += "1. Check your Gemini API key configuration\n"
            error_msg += "2. Ensure you have sufficient API quota\n"
            error_msg += "3. Try using a smaller dataset\n"
            error_msg += "4. Check your internet connection\n"
            error_msg += "5. Verify the API key has the correct permissions\n\n"
            error_msg += "Please try again or contact support."

        return error_msg

def generate_visualization(df, target_column):
    """Generate visualizations for the dataset."""
    try:
        plt.style.use('default')
        fig, axes = plt.subplots(4, 1, figsize=(6, 24))
        fig.patch.set_facecolor('#1e293b')

        # Plot 1: Target Distribution
        ax1 = axes[0]
        if target_column in df.columns:
            target_data = df[target_column]
            if target_data.dtype in ['object', 'category'] or target_data.nunique() < 10:
                # Categorical target
                counts = target_data.value_counts()
                colors = plt.cm.Set3(range(len(counts)))
                wedges, texts, autotexts = ax1.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                                                   colors=colors, startangle=90, textprops={'color': 'white'})
                ax1.set_title(f'Target Distribution: {target_column}', color='white', fontsize=14, pad=20)
            else:
                # Numerical target
                ax1.hist(target_data.dropna(), bins=30, color='#6366f1', edgecolor='white', alpha=0.7)
                ax1.set_title(f'Target Distribution: {target_column}', color='white', fontsize=14, pad=20)
                ax1.set_xlabel('Value', color='white')
                ax1.set_ylabel('Frequency', color='white')
        else:
            ax1.text(0.5, 0.5, 'Target column not found', ha='center', va='center', 
                    color='white', fontsize=12, transform=ax1.transAxes)
            ax1.set_title('Target Distribution', color='white', fontsize=14, pad=20)
        
        # Plot 2: Missing Values
        ax2 = axes[1]
        missing_values = df.isnull().sum()
        missing_values = missing_values[missing_values > 0]
        if len(missing_values) > 0:
            bars = ax2.bar(range(len(missing_values)), missing_values.values, color='#ef4444')
            ax2.set_title('Missing Values by Column', color='white', fontsize=14, pad=20)
            ax2.set_xlabel('Columns', color='white')
            ax2.set_ylabel('Missing Count', color='white')
            ax2.set_xticks(range(len(missing_values)))
            ax2.set_xticklabels(missing_values.index, rotation=45, ha='right', color='white')
            ax2.tick_params(colors='white')
        else:
            ax2.text(0.5, 0.5, 'No Missing Values Found', ha='center', va='center',
                    color='#10b981', fontsize=14, fontweight='bold', transform=ax2.transAxes)
            ax2.set_title('Missing Values Analysis', color='white', fontsize=14, pad=20)

        # Plot 3: Numeric Features Distribution
        ax3 = axes[2]
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        if len(numeric_cols) > 0:
            # Remove target if it's numeric
            if target_column in numeric_cols:
                numeric_cols.remove(target_column)

            if len(numeric_cols) > 0:
                # Plot first 3 numeric columns
                cols_to_plot = numeric_cols[:3]
                for col in cols_to_plot:
                    ax3.hist(df[col].dropna(), bins=30, alpha=0.6, label=col)
                ax3.set_title('Numeric Features Distribution', color='white', fontsize=14, pad=20)
                ax3.set_xlabel('Value', color='white')
                ax3.set_ylabel('Frequency', color='white')
                ax3.legend(facecolor='#1e293b', edgecolor='white', labelcolor='white')
            else:
                ax3.text(0.5, 0.5, 'No numeric features (excluding target)', ha='center', va='center',
                        color='white', fontsize=12, transform=ax3.transAxes)
                ax3.set_title('Numeric Features', color='white', fontsize=14, pad=20)
        else:
            ax3.text(0.5, 0.5, 'No numeric columns found', ha='center', va='center',
                    color='white', fontsize=12, transform=ax3.transAxes)
            ax3.set_title('Numeric Features', color='white', fontsize=14, pad=20)

        # Plot 4: Correlation Heatmap (if enough numeric columns)
        ax4 = axes[3]
        if len(numeric_cols) >= 2:
            correlation = df[numeric_cols].corr()
            im = ax4.imshow(correlation, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
            ax4.set_title('Feature Correlation Matrix', color='white', fontsize=14, pad=20)
            ax4.set_xticks(range(len(numeric_cols)))
            ax4.set_yticks(range(len(numeric_cols)))
            ax4.set_xticklabels(numeric_cols, rotation=45, ha='right', color='white', fontsize=8)
            ax4.set_yticklabels(numeric_cols, color='white', fontsize=8)
            plt.colorbar(im, ax=ax4).ax.tick_params(colors='white')
        else:
            ax4.text(0.5, 0.5, 'Insufficient numeric columns\nfor correlation matrix',
                    ha='center', va='center', color='white', fontsize=12, transform=ax4.transAxes)
            ax4.set_title('Correlation Matrix', color='white', fontsize=14, pad=20)
        
        # Style all axes
        for ax in axes.flat:
            ax.set_facecolor('#0f172a')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('white')
        
        plt.tight_layout()
        
        # Save to bytes
        img_bytes = BytesIO()
        plt.savefig(img_bytes, format='png', dpi=100, bbox_inches='tight', 
                   facecolor=fig.get_facecolor(), edgecolor='none')
        img_bytes.seek(0)
        plt.close(fig)
        
        return base64.b64encode(img_bytes.getvalue()).decode('utf-8')
        
    except Exception as e:
        print(f"Visualization error: {str(e)}")
        # Return a placeholder image or None
        return None

@app.route('/', methods=['GET', 'POST'])
def index():
    """Main page handler."""
    report = None
    data_preview = None
    visualization = None
    columns = []
    selected_file = None
    selected_target = None
    additional_params = ""
    
    # Check for uploaded file in session
    current_file_path = session.get('current_file_path')
    if current_file_path and os.path.exists(current_file_path):
        try:
            # Load the file
            if current_file_path.endswith('.csv'):
                df = pd.read_csv(current_file_path)
            else:
                df = pd.read_excel(current_file_path)
            
            # Get data preview (limit rows for display)
            data_preview = df.head(10).to_html(
                classes='table-auto w-full text-sm',
                index=False,
                border=0
            )
            columns = list(df.columns)
            selected_file = os.path.basename(current_file_path)
            
        except Exception as e:
            print(f"Error loading file: {str(e)}")
            session.pop('current_file_path', None)
    
    if request.method == 'POST':
        action = request.form.get('action', '')
        
        if action == 'upload':
            # Handle file upload
            if 'dataset' not in request.files:
                return jsonify({'error': 'No file uploaded'}), 400
            
            file = request.files['dataset']
            
            if file.filename == '':
                return jsonify({'error': 'No file selected'}), 400
            
            if not allowed_file(file.filename):
                return jsonify({'error': 'File type not allowed. Please upload CSV or Excel files.'}), 400
            
            try:
                # Save file
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)
                
                # Store file path in session
                session['current_file_path'] = file_path
                
                # Load file to get columns
                if filename.endswith('.csv'):
                    df = pd.read_csv(file_path)
                else:
                    df = pd.read_excel(file_path)
                
                # Limit file size for preview
                if df.shape[0] > 10000:
                    df = df.head(10000)  # Limit to 10k rows for preview
                
                return jsonify({
                    'success': True,
                    'filename': filename,
                    'columns': list(df.columns),
                    'shape': f"{df.shape[0]} rows, {df.shape[1]} columns",
                    'preview': df.head(5).to_dict(orient='records')
                })
                
            except Exception as e:
                return jsonify({'error': f'Error processing file: {str(e)}'}), 400
        
        elif action == 'visualize':
            # Handle visualization
            if 'current_file_path' not in session:
                return jsonify({'error': 'Please upload a file first'}), 400
            
            target = request.form.get('target', '')
            if not target:
                return jsonify({'error': 'Please select a target column'}), 400
            
            try:
                file_path = session['current_file_path']
                if file_path.endswith('.csv'):
                    df = pd.read_csv(file_path)
                else:
                    df = pd.read_excel(file_path)
                
                # Limit data for visualization
                if df.shape[0] > 10000:
                    df = df.sample(10000, random_state=42)
                
                # Generate visualization
                visualization = generate_visualization(df, target)
                
                if visualization:
                    return jsonify({
                        'success': True,
                        'visualization': visualization,
                        'message': 'Visualization generated successfully'
                    })
                else:
                    return jsonify({'error': 'Failed to generate visualization'}), 400
                    
            except Exception as e:
                return jsonify({'error': f'Error generating visualization: {str(e)}'}), 400
        
        elif action == 'analyze':
            # Handle full analysis
            if 'current_file_path' not in session:
                return jsonify({'error': 'Please upload a file first'}), 400
            
            target = request.form.get('target', '')
            notes = request.form.get('additional_params', '')
            
            if not target:
                return jsonify({'error': 'Please select a target column'}), 400
            
            try:
                file_path = session['current_file_path']
                if file_path.endswith('.csv'):
                    df = pd.read_csv(file_path)
                else:
                    df = pd.read_excel(file_path)
                
                # Limit data for analysis to prevent timeout
                if df.shape[0] > 5000:
                    df_sample = df.sample(5000, random_state=42)
                    print(f"Sampling 5000 rows from {df.shape[0]} total rows for analysis")
                else:
                    df_sample = df
                
                # Generate analysis report
                print("Generating analysis with Gemini AI...")
                report = analyze_with_gemini(df_sample, target, notes)
                print(f"Analysis generated: {len(report) if report else 0} characters")
                
                # Generate visualization
                visualization = generate_visualization(df_sample, target)
                
                return jsonify({
                    'success': True,
                    'report': report,
                    'visualization': visualization,
                    'message': 'Analysis completed successfully'
                })
                
            except Exception as e:
                print(f"Error during analysis: {str(e)}")
                return jsonify({'error': f'Error during analysis: {str(e)}'}), 400
        
        elif action == 'clear':
            # Clear session and uploaded files
            if 'current_file_path' in session:
                file_path = session['current_file_path']
                if os.path.exists(file_path):
                    try:
                        os.remove(file_path)
                    except:
                        pass
                session.pop('current_file_path', None)
            
            return jsonify({'success': True, 'message': 'Session cleared'})
    
    return render_template('index.html',
                         report=report,
                         data_preview=data_preview,
                         visualization=visualization,
                         columns=columns,
                         selected_file=selected_file,
                         selected_target=selected_target,
                         additional_params=additional_params)

@app.route('/api/columns', methods=['POST'])
def get_columns():
    """API endpoint to get columns from uploaded file."""
    if 'dataset' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['dataset']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)
        
        # Limit preview size
        if df.shape[0] > 10000:
            df = df.head(10000)
        
        return jsonify({
            'success': True,
            'columns': list(df.columns),
            'shape': f"{df.shape[0]} rows, {df.shape[1]} columns",
            'sample': df.head(5).to_dict(orient='records')
        })
        
    except Exception as e:
        return jsonify({'error': f'Error reading file: {str(e)}'}), 400

@app.route('/export', methods=['POST'])
def export_report():
    """Export the report in various formats."""
    report = request.form.get('report', '')
    format_type = request.form.get('format', 'md').lower()

    if not report:
        return "No report to export", 400

    if format_type == 'md':
        # Create a markdown file
        response = BytesIO()
        response.write(report.encode('utf-8'))
        response.seek(0)

        return send_file(
            response,
            as_attachment=True,
            download_name='ml_analysis_report.md',
            mimetype='text/markdown'
        )



    elif format_type == 'pdf':
        # Create a PDF document using FPDF
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=16, style='B')
        pdf.cell(200, 10, txt="ML Analysis Report", ln=True, align='C')
        pdf.ln(10)

        pdf.set_font("Arial", size=12)

        # Split report into lines and process
        lines = report.split('\n')

        for line in lines:
            line = line.strip()
            if line.startswith('# '):
                # Main heading
                pdf.set_font("Arial", size=14, style='B')
                pdf.cell(200, 10, txt=line[2:], ln=True)
                pdf.set_font("Arial", size=12)
                pdf.ln(5)
            elif line.startswith('## '):
                # Sub heading
                pdf.set_font("Arial", size=13, style='B')
                pdf.cell(200, 10, txt=line[3:], ln=True)
                pdf.set_font("Arial", size=12)
                pdf.ln(3)
            elif line.startswith('### '):
                # Sub-sub heading
                pdf.set_font("Arial", size=12, style='B')
                pdf.cell(200, 10, txt=line[4:], ln=True)
                pdf.set_font("Arial", size=12)
                pdf.ln(3)
            elif line.startswith('- ') or line.startswith('* '):
                # Bullet point
                pdf.cell(200, 10, txt='• ' + line[2:], ln=True)
            elif line.startswith('1. ') or line.startswith('2. ') or line.startswith('3. ') or line.startswith('4. ') or line.startswith('5. '):
                # Numbered list
                pdf.cell(200, 10, txt=line, ln=True)
            elif line == '':
                # Empty line
                pdf.ln(5)
            else:
                # Regular text - handle long lines
                if len(line) > 80:
                    # Split long lines
                    words = line.split()
                    current_line = ""
                    for word in words:
                        if len(current_line + " " + word) < 80:
                            current_line += " " + word if current_line else word
                        else:
                            if current_line:
                                pdf.cell(200, 10, txt=current_line, ln=True)
                            current_line = word
                    if current_line:
                        pdf.cell(200, 10, txt=current_line, ln=True)
                else:
                    pdf.cell(200, 10, txt=line, ln=True)

        # Save to BytesIO
        response = BytesIO()
        pdf.output(response)
        response.seek(0)

        return send_file(
            response,
            as_attachment=True,
            download_name='ml_analysis_report.pdf',
            mimetype='application/pdf'
        )

    else:
        return "Unsupported format", 400

@app.route('/test_api', methods=['GET'])
def test_api():
    """Test the Gemini API connection."""
    try:
        # Test with a simple prompt
        response = client.models.generate_content(
            model="models/gemini-2.5-flash",
            contents="Say 'API is working' in 5 words or less."
        )

        return jsonify({
            'success': True,
            'message': 'API is working correctly!',
            'response': response.text,
            'api_key_set': bool(API_KEY)
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'api_key_set': bool(API_KEY),
            'available_models': ['gemini-1.5-flash', 'gemini-1.0-pro']
        })

@app.route('/list_models', methods=['GET'])
def list_models():
    """List available Gemini models."""
    try:
        models = client.list_models()
        model_list = []
        for model in models:
            model_list.append({
                'name': model.name,
                'display_name': model.display_name,
                'description': model.description,
                'supported_methods': model.supported_generation_methods
            })
        
        return jsonify({
            'success': True,
            'models': model_list
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'api_configured': bool(API_KEY),
        'upload_folder': app.config['UPLOAD_FOLDER'],
        'flask_version': '3.0.0',
        'pandas_version': pd.__version__
    })

if __name__ == '__main__':
    print("=" * 60)
    print("ML Consultant AI - Starting...")
    print("=" * 60)
    print(f"Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"API Key configured: {'Yes' if API_KEY else 'No'}")
    
    if not API_KEY:
        print("\nWARNING: GEMINI_API_KEY not found!")
        print("Please create a .env file with your API key.")
        print("Example: GEMINI_API_KEY=your_key_here")
        print("\nGet your API key from: https://makersuite.google.com/app/apikey")
    
    print("\n" + "=" * 60)
    print("Server starting on http://localhost:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)