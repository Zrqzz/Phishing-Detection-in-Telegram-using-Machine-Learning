from flask import Flask, request, jsonify
from datetime import datetime
import json
import os
from pathlib import Path
import uuid

app = Flask(__name__)

# Path to explanations.json
EXPLANATIONS_FILE = Path(__file__).resolve().parent.parent / "config" / "explanations.json"


def load_explanations():
    """Load explanations from JSON file."""
    if EXPLANATIONS_FILE.exists():
        try:
            with open(EXPLANATIONS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}
    return {}


def save_explanations(data):
    """Save explanations to JSON file."""
    with open(EXPLANATIONS_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


@app.route('/save', methods=['POST'])
def save_analysis():
    """Save analysis data with structured format."""
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['message', 'label', 'confidence']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Generate unique ID
        entry_id = str(uuid.uuid4())
        
        # Create entry with all fields
        entry = {
            'message': data.get('message', ''),
            'url': data.get('url', ''),
            'label': data['label'],
            'confidence': float(data['confidence']),
            'features': data.get('features', {}),
            'heuristics': data.get('heuristics', {}),
            'source': data.get('source', 'unknown'),
            'chat_id': data.get('chat_id'),
            'user': data.get('user', ''),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # Load existing explanations
        explanations = load_explanations()
        
        # Add new entry
        explanations[entry_id] = entry
        
        # Save to file
        save_explanations(explanations)
        
        return jsonify({
            'success': True,
            'id': entry_id,
            'message': 'Analysis saved successfully'
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/explain', methods=['GET'])
def get_explanation():
    """Get explanation by ID."""
    try:
        entry_id = request.args.get('id')
        
        if not entry_id:
            return jsonify({'error': 'Missing required parameter: id'}), 400
        
        # Load explanations
        explanations = load_explanations()
        
        # Get entry
        if entry_id not in explanations:
            return jsonify({'error': 'Entry not found'}), 404
        
        entry = explanations[entry_id]
        
        # Return all fields
        return jsonify({
            'success': True,
            'data': entry
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(
        debug=True, 
        host="0.0.0.0", 
        port=5000
        
    )

