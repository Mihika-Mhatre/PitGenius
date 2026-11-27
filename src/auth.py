"""
Authentication module for PitGenius dashboard.
Simple session-based authentication for data security.
"""

import streamlit as st
import pandas as pd
import hashlib
import json
from pathlib import Path
from typing import Optional, Dict
import logging

logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent.parent
AUTH_FILE = BASE_DIR / 'data' / 'users.json'


def init_auth():
    """Initialize authentication system with default admin user."""
    AUTH_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    if not AUTH_FILE.exists():
        # Create default admin user
        default_users = {
            'admin': {
                'password_hash': hashlib.sha256('admin123'.encode()).hexdigest(),
                'role': 'admin',
                'name': 'Administrator'
            }
        }
        with open(AUTH_FILE, 'w') as f:
            json.dump(default_users, f)
        logger.info("Created default admin user (username: admin, password: admin123)")
    
    return load_users()


def load_users() -> Dict:
    """Load users from file."""
    if AUTH_FILE.exists():
        with open(AUTH_FILE, 'r') as f:
            return json.load(f)
    return {}


def save_users(users: Dict):
    """Save users to file."""
    with open(AUTH_FILE, 'w') as f:
        json.dump(users, f)


def hash_password(password: str) -> str:
    """Hash password using SHA256."""
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(username: str, password: str) -> bool:
    """Verify user credentials."""
    users = load_users()
    
    if username not in users:
        return False
    
    password_hash = hash_password(password)
    return users[username]['password_hash'] == password_hash


def login_page():
    """Render login page."""
    st.markdown("""
    <style>
        .login-container {
            max-width: 400px;
            margin: 100px auto;
            padding: 2rem;
            background-color: #111111;
            border: 1px solid #2a2a2a;
            border-radius: 8px;
        }
        .login-title {
            text-align: center;
            color: #e8e8e8;
            font-family: 'Barlow Condensed', sans-serif;
            font-size: 2rem;
            margin-bottom: 2rem;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="login-container">
        <h1 class="login-title">🏎️ PitGenius</h1>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("### Login")
        
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        
        col_login, col_forgot = st.columns(2)
        
        with col_login:
            if st.button("Login", use_container_width=True):
                if verify_password(username, password):
                    st.session_state['authenticated'] = True
                    st.session_state['username'] = username
                    st.success("Login successful!")
                    st.rerun()
                else:
                    st.error("Invalid username or password")
        
        with col_forgot:
            if st.button("Forgot Password?", use_container_width=True):
                st.info("Contact administrator to reset password")
        
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #666666; font-size: 0.8rem;">
            Default: admin / admin123
        </div>
        """, unsafe_allow_html=True)


def check_authentication():
    """Check if user is authenticated."""
    if 'authenticated' not in st.session_state:
        st.session_state['authenticated'] = False
    
    if not st.session_state['authenticated']:
        login_page()
        return False
    
    return True


def logout():
    """Logout current user."""
    st.session_state['authenticated'] = False
    st.session_state['username'] = None
    st.rerun()


def render_logout_button():
    """Render logout button in sidebar."""
    if st.session_state.get('authenticated', False):
        username = st.session_state.get('username', 'Unknown')
        st.sidebar.markdown(f"### 👤 {username}")
        if st.sidebar.button("Logout", use_container_width=True):
            logout()


def add_user(username: str, password: str, role: str = 'user', name: str = ''):
    """Add a new user (admin only)."""
    users = load_users()
    
    if username in users:
        return False, "Username already exists"
    
    users[username] = {
        'password_hash': hash_password(password),
        'role': role,
        'name': name or username
    }
    
    save_users(users)
    return True, "User added successfully"


def remove_user(username: str):
    """Remove a user (admin only)."""
    users = load_users()
    
    if username not in users:
        return False, "User not found"
    
    if username == 'admin':
        return False, "Cannot remove admin user"
    
    del users[username]
    save_users(users)
    return True, "User removed successfully"


def is_admin(username: str) -> bool:
    """Check if user has admin role."""
    users = load_users()
    return users.get(username, {}).get('role') == 'admin'


def render_admin_panel():
    """Render admin panel for user management."""
    st.markdown("### 👑 Admin Panel")
    
    users = load_users()
    
    # Add new user using form
    with st.form("add_user_form"):
        st.markdown("#### Add New User")
        col1, col2 = st.columns(2)
        with col1:
            new_username = st.text_input("Username")
            new_password = st.text_input("Password", type="password")
        with col2:
            new_role = st.selectbox("Role", ["user", "admin"])
            new_name = st.text_input("Full Name (optional)")
        
        submitted = st.form_submit_button("Add User")
        if submitted:
            success, message = add_user(new_username, new_password, new_role, new_name)
            if success:
                st.success(message)
                st.rerun()
            else:
                st.error(message)
    
    st.markdown("---")
    
    # Remove user using form
    with st.form("remove_user_form"):
        st.markdown("#### Remove User")
        user_to_remove = st.selectbox("Select User", [u for u in users.keys() if u != 'admin'])
        
        submitted = st.form_submit_button("Remove User")
        if submitted:
            success, message = remove_user(user_to_remove)
            if success:
                st.success(message)
                st.rerun()
            else:
                st.error(message)
    
    st.markdown("---")
    
    # List users
    st.markdown("#### Current Users")
    user_data = []
    for username, data in users.items():
        user_data.append({
            'Username': username,
            'Name': data.get('name', ''),
            'Role': data.get('role', 'user')
        })
    
    st.dataframe(pd.DataFrame(user_data), use_container_width=True, hide_index=True)


def main():
    """Test authentication."""
    init_auth()
    
    print("Users loaded:")
    users = load_users()
    for username, data in users.items():
        print(f"  {username}: {data['role']}")


if __name__ == '__main__':
    main()
