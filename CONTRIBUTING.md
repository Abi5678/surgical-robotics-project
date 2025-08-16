# Contributing to Surgical Robotics Development Project

Thank you for your interest in contributing to the Surgical Robotics Development Project! This document provides guidelines and information for contributors.

## Code of Conduct

This project is committed to providing a welcoming and inclusive environment for all contributors. We expect all participants to:

- Be respectful and considerate of others
- Focus on what is best for the community
- Show empathy towards other community members

## How Can I Contribute?

### Reporting Bugs

- Use the GitHub issue tracker
- Include detailed steps to reproduce the bug
- Provide system information (OS, Python version, etc.)
- Include error messages and stack traces

### Suggesting Enhancements

- Use the GitHub issue tracker with the "enhancement" label
- Describe the proposed feature in detail
- Explain why this feature would be useful
- Include mockups or examples if applicable

### Contributing Code

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Make your changes**
4. **Test your changes**: Ensure all tests pass
5. **Commit your changes**: Use clear, descriptive commit messages
6. **Push to your fork**: `git push origin feature/amazing-feature`
7. **Create a Pull Request**

### Code Style Guidelines

- Follow PEP 8 for Python code
- Use meaningful variable and function names
- Add docstrings for all public functions and classes
- Include type hints where appropriate
- Write unit tests for new functionality

### Commit Message Format

Use clear, descriptive commit messages:

```
feat: add new tissue recognition algorithm
fix: resolve collision detection bug
docs: update installation instructions
test: add unit tests for robot control
```

## Development Setup

1. Clone the repository
2. Create a virtual environment: `python3.11 -m venv surgical_robotics_env`
3. Activate the environment: `source surgical_robotics_env/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Run tests: `python -m pytest tests/`

## Testing

- Write tests for new functionality
- Ensure all existing tests pass
- Aim for good test coverage
- Use pytest for testing

## Documentation

- Update README.md for user-facing changes
- Add docstrings for new functions and classes
- Update configuration examples if needed
- Document any new dependencies

## Pull Request Process

1. Ensure your code follows the project's style guidelines
2. Update documentation as needed
3. Add tests for new functionality
4. Ensure all tests pass
5. Update the CHANGELOG.md if applicable
6. Request review from maintainers

## Questions or Need Help?

- Open an issue for questions
- Join our community discussions
- Contact the maintainers directly

## License

By contributing to this project, you agree that your contributions will be licensed under the MIT License.

Thank you for contributing to the Surgical Robotics Development Project!
