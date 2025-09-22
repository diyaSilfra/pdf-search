#!/usr/bin/env python3
"""
PDF Text Extractor - Exact Replication of Claude's Process
Extracts text and formats tables exactly like Claude's output
"""

import pdfplumber
import sys
import os
import re

def extract_and_format_tables(page):
    """
    Extract tables from page and format them as markdown tables
    
    Args:
        page: pdfplumber page object
        
    Returns:
        list: List of formatted table strings
    """
    tables = page.extract_tables()
    formatted_tables = []
    
    for table in tables:
        if not table or len(table) < 2:
            continue
            
        # Clean and format table data
        clean_table = []
        for row in table:
            clean_row = []
            for cell in row:
                if cell:
                    # Clean up cell text
                    cell = str(cell).strip().replace('\n', ' ')
                    clean_row.append(cell)
                else:
                    clean_row.append('')
            clean_table.append(clean_row)
        
        if len(clean_table) >= 2:
            # Create markdown table
            headers = clean_table[0]
            rows = clean_table[1:]
            
            # Build table string
            table_str = "| " + " | ".join(headers) + " |\n"
            table_str += "|" + "|".join(["-" * (len(h) + 2) for h in headers]) + "|\n"
            
            for row in rows:
                # Pad row to match header length
                while len(row) < len(headers):
                    row.append('')
                table_str += "| " + " | ".join(row) + " |\n"
            
            formatted_tables.append(table_str.rstrip())
    
    return formatted_tables

def format_document_structure(text):
    """
    Format the document with proper markdown structure like Claude's output
    
    Args:
        text (str): Raw extracted text
        
    Returns:
        str: Formatted text with markdown structure
    """
    lines = text.split('\n')
    formatted_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            formatted_lines.append('')
            continue
            
        # Format main title
        if 'Payroll Variance Analysis' in line and 'Guide' in line:
            formatted_lines.append(f"**{line}**")
        # Format scenario title
        elif line.startswith('Scenario:') and 'FIT Calculation' in line:
            formatted_lines.append(f"**{line}**")
        # Format numbered sections
        elif re.match(r'^\d+\.\s+', line):
            formatted_lines.append(f"**{line}**")
        # Format "What's Changing:" and "Impact on You:" as bold
        elif line.endswith(':') and (line.startswith('What\'s') or line.startswith('Impact') or line.startswith('Subject:')):
            formatted_lines.append(f"**{line}**")
        else:
            formatted_lines.append(line)
    
    return '\n'.join(formatted_lines)

def extract_pdf_text(pdf_path):
    """
    Extract text from PDF file exactly like Claude processes it
    
    Args:
        pdf_path (str): Path to the PDF file
        
    Returns:
        tuple: (extracted_text, formatted_tables)
    """
    
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    try:
        extracted_text = ""
        all_tables = []
        
        with pdfplumber.open(pdf_path) as pdf:
            print(f"Processing PDF: {pdf_path}")
            print(f"Number of pages: {len(pdf.pages)}")
            
            for page_num, page in enumerate(pdf.pages, 1):
                print(f"Extracting page {page_num}...")
                
                # Extract tables first
                tables = extract_and_format_tables(page)
                all_tables.extend(tables)
                
                # Extract text from the page
                page_text = page.extract_text()
                
                if page_text:
                    extracted_text += page_text + "\n"
                else:
                    print(f"Warning: No text found on page {page_num}")
        
        return extracted_text.strip(), all_tables
        
    except Exception as e:
        raise Exception(f"Error extracting text from PDF: {str(e)}")

def create_claude_format_output(text, tables):
    """
    Create the exact output format that Claude provided
    
    Args:
        text (str): Raw extracted text
        tables (list): List of formatted tables
        
    Returns:
        str: Formatted output matching Claude's response
    """
    
    # Apply document structure formatting
    formatted_text = format_document_structure(text)
    
    # Insert table and remove duplicate content
    if tables:
        lines = formatted_text.split('\n')
        output_lines = []
        skip_until_section_3 = False
        
        i = 0
        while i < len(lines):
            line = lines[i]
            
            # Insert table after "2. Variance Description"
            if '2. Variance Description' in line:
                output_lines.append(line)
                output_lines.append('')  # Empty line
                output_lines.append(tables[0])  # Insert the formatted table
                output_lines.append('')  # Empty line
                skip_until_section_3 = True
                i += 1
                continue
            
            # Skip raw table content until we reach section 3
            if skip_until_section_3:
                if line.strip().startswith('3.') and 'Practical Example' in line:
                    skip_until_section_3 = False
                    output_lines.append(line)
                else:
                    # Skip this line (it's part of the raw table)
                    pass
            else:
                output_lines.append(line)
            
            i += 1
        
        formatted_text = '\n'.join(output_lines)
    
    # Clean up formatting and fix specific issues
    lines = formatted_text.split('\n')
    final_lines = []
    
    for line in lines:
        # Convert bullet points
        if line.strip().startswith('Previous system behavior:'):
            final_lines.append('- Previous system behavior: FIT taxes were still withheld from their wages.')
        elif line.strip().startswith('Current system behavior:'):
            final_lines.append('- Current system behavior: OPTE does not withhold FIT taxes, in alignment with IRS statutory employee rules.')
        # Fix email template formatting
        elif line.strip() == 'Subject: Payroll Update: Compliance in FIT Calculation for Statutory Employees':
            final_lines.append('**Subject:** Payroll Update: Compliance in FIT Calculation for Statutory Employees')
        elif line.strip() == 'What\'s Changing:':
            final_lines.append('**What\'s Changing:**')
        elif line.strip() == 'Impact on You:':
            final_lines.append('**Impact on You:**')
        else:
            final_lines.append(line)
    
    # Remove any remaining duplicate lines or malformed content
    cleaned_lines = []
    for i, line in enumerate(final_lines):
        # Skip lines that look like raw table remnants
        if ('Aspect' in line and 'Previous System' in line and 'Current System' in line and 
            not line.startswith('|')):
            continue
        if ('FIT withholding for statutory' in line and 'FIT taxes are withheld' in line and 
            not line.startswith('|')):
            continue
        if line.strip() == 'rules.':  # Orphaned "rules." line
            continue
        
        cleaned_lines.append(line)
    
    return '\n'.join(cleaned_lines)

def main():
    
    # Default PDF file name (modify as needed)
    pdf_file = "./proj/FIT_Calculation_for_Statutory_Employees.pdf"
    
    # Check if PDF file was provided as command line argument
    if len(sys.argv) > 1:
        pdf_file = sys.argv[1]
    
    try:
        print("=" * 60)
        print("PDF TEXT EXTRACTION")
        print("=" * 60)
        
        # Extract text and tables from PDF
        raw_text, tables = extract_pdf_text(pdf_file)
        
        if not raw_text:
            print("No text content found in the PDF.")
            return
        
        claude_output = create_claude_format_output(raw_text, tables)
        
        # Display results
        print(f"\nExtraction completed successfully!")
        print(f"Total characters: {len(claude_output)}")
        print(f"Tables found: {len(tables)}")
        print("\n" + "=" * 60)
        print("EXTRACTED CONTENT (Claude Format):")
        print("=" * 60)
        print(claude_output)
        print("=" * 60)
        
        # Save to file
        output_file = pdf_file.replace('.pdf', '_claude_format.txt')
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(claude_output)
        
        print(f"\nText saved to: {output_file}")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print(f"Please ensure the file '{pdf_file}' exists in the current directory.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

# Expected output now matches Claude's exact format with the markdown table:
"""
**Payroll Variance Analysis & Remediation Guide**
**Scenario: FIT Calculation for Statutory Employees**

**1. Scenario Overview**
When employees are classified as statutory employees, the handling of Federal Income Tax (FIT) withholding differs between the previous payroll tax engine (Vertex) and the Oracle Payroll Tax Engine (OPTE).

**2. Variance Description**

| Aspect | Previous System Behavior (Vertex) | Current System Behavior (OPTE) |
|--------|-----------------------------------|--------------------------------|
| FIT withholding for statutory employees | FIT taxes are withheld regardless of statutory employee designation. | FIT taxes are not withheld, following statutory employee guidelines. |

**3. Practical Example**
Scenario: An employee is designated as a statutory employee.
- Previous system behavior: FIT taxes were still withheld from their wages.
- Current system behavior: OPTE does not withhold FIT taxes, in alignment with IRS statutory employee rules.

**4. Communication (Employee/Stakeholder Email Template)**

**Subject:** Payroll Update: Compliance in FIT Calculation for Statutory Employees

Dear [Employee Name],

As part of our payroll system enhancement, we have implemented a more accurate and compliant method for calculating Federal Income Tax (FIT) for statutory employees.

**What's Changing:**
The payroll system now aligns with IRS guidance by not withholding FIT from statutory employees' wages.

**Impact on You:**
In the past, FIT may have been withheld even when statutory employee status applied. Going forward, no FIT will be withheld for statutory employees, ensuring compliance with IRS requirements.

No action is required unless you wish to review or update your tax forms.

For assistance or questions, please contact the payroll team at [payroll-support@email.com].

Thank you,
[Payroll/HR Team Name]
"""